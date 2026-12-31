"""Exercise the room callbacks with distinguishable synthetic tracks."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from threading import Event
from zipfile import ZipFile

import pandas as pd

import app
from methods import mcp


def track(tmp_path, name, animal, west, columns="longitude,latitude"):
    path = tmp_path / name
    offsets = ((0, 0), (.05, .1), (.05, 0), (.1, .15))
    path.write_text(f"{columns},animal_id\n" + "".join(
        f"{west + x},{45 + y},{animal}\n" for x, y in offsets
    ))
    return path


def archive_data(path):
    with ZipFile(path) as archive:
        rows = pd.read_csv(BytesIO(archive.read("reproducible_scripts/input_data.csv")))
        features = json.loads(archive.read("mcps_all.geojson"))["features"]
        return set(rows.animal_id), {feature["properties"]["animal_id"] for feature in features}, set(archive.namelist())


def upload(path, session="study"):
    return app._handle_upload_initial_ui(str(path), [], session, [])


def analyze(session="study"):
    return list(app.handle_chat([], "100% MCP", session, []))[-1]


def test_rejected_csv_preserves_active_map_archive_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    upload(track(tmp_path, "alpha.csv", "Alpha", -122), "failed")
    first = analyze("failed")[2]["value"]
    expected = archive_data(first)
    malformed = tmp_path / "rejected.csv"
    malformed.write_bytes(b"")
    rejected = upload(malformed, "failed")
    assert "alpha.csv" in rejected[0][-1]["content"]
    assert rejected[5] == rejected[6] == {"__type__": "update"}
    assert archive_data(first) == expected
    uploaded, produced = app._move_files_entries("failed")
    assert [item["name"] for item in uploaded] == ["alpha.csv"]
    assert {item["source"] for item in produced} == {"alpha.csv"}
    assert archive_data(analyze("failed")[2]["value"])[:2] == ({"Alpha"}, {"Alpha"})


def test_valid_replacement_hides_current_archive_and_preserves_both_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    upload(track(tmp_path, "alpha.csv", "Alpha", -122), "replaced")
    first = analyze("replaced")
    replacement = upload(track(tmp_path, "beta.csv", "Beta", -119), "replaced")
    assert replacement[6] == {"value": None, "visible": False, "__type__": "update"}
    second = analyze("replaced")
    assert first[2]["value"] != second[2]["value"]
    assert archive_data(first[2]["value"])[:2] == ({"Alpha"}, {"Alpha"})
    assert archive_data(second[2]["value"])[:2] == ({"Beta"}, {"Beta"})
    assert first[0][-1]["content"].split("](")[-1] != second[0][-1]["content"].split("](")[-1]


def test_reverse_upload_completion_keeps_latest_request(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    alpha = track(tmp_path, "first.csv", "First", -122)
    beta = track(tmp_path, "second.csv", "Second", -119)
    slow_started, release = Event(), Event()
    read_csv = app.pd.read_csv

    def read(path, *args, **kwargs):
        if str(path).endswith("first.csv"):
            slow_started.set()
            assert release.wait(10)
        return read_csv(path, *args, **kwargs)

    monkeypatch.setattr(app.pd, "read_csv", read)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(upload, alpha, "reverse")
        try:
            assert slow_started.wait(10)
            upload(beta, "reverse")
        finally:
            release.set()
        pending.result(timeout=10)
    assert archive_data(analyze("reverse")[2]["value"])[:2] == ({"Second"}, {"Second"})


def test_analysis_and_replacement_have_separate_scientific_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    upload(track(tmp_path, "alpha.csv", "Alpha", -122), "overlap")
    real_mcp = mcp.add_mcps
    entered, release = Event(), Event()

    def hold_alpha(df, levels):
        if set(df.animal_id) == {"Alpha"}:
            entered.set()
            assert release.wait(10)
        return real_mcp(df, levels)

    monkeypatch.setattr(mcp, "add_mcps", hold_alpha)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(analyze, "overlap")
        try:
            assert entered.wait(10)
            upload(track(tmp_path, "beta.csv", "Beta", -119), "overlap")
        finally:
            release.set()
        stale = pending.result(timeout=10)
    assert stale[1] == stale[2] == {"__type__": "update"}
    _, produced = app._move_files_entries("overlap")
    earlier = next(file for file in produced if file["name"] == "spatchat_results.zip")
    assert earlier["source"] == "alpha.csv"
    assert archive_data(earlier["path"])[:2] == ({"Alpha"}, {"Alpha"})
    assert archive_data(analyze("overlap")[2]["value"])[:2] == ({"Beta"}, {"Beta"})


def test_alias_coordinates_and_first_archive_area_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    output = upload(track(tmp_path, "alias.csv", "Alias", -122, "lon,lat"), "alias")
    assert output[2] == ""
    assert "data-track-summary" in output[5]
    _, _, names = archive_data(analyze("alias")[2]["value"])
    assert "home_range_areas_chart.png" in names


def test_two_runs_for_same_dataset_keep_separate_parameters_and_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    upload(track(tmp_path, "shared.csv", "Same", -122), "same")
    entered, release = Event(), Event()
    real_mcp = mcp.add_mcps

    def hold_earlier(df, levels):
        if levels == [95]:
            entered.set()
            assert release.wait(10)
        return real_mcp(df, levels)

    def run(prompt):
        return list(app.handle_chat([], prompt, "same", []))[-1]

    monkeypatch.setattr(mcp, "add_mcps", hold_earlier)
    with ThreadPoolExecutor() as pool:
        earlier = pool.submit(run, "MCP 95")
        try:
            assert entered.wait(10)
            visible = run("100% MCP")
        finally:
            release.set()
        stale = earlier.result(timeout=10)
    assert stale[2] == {"__type__": "update"}
    _, rows = app._move_files_entries("same")
    archives = [row for row in rows if row["name"] == "spatchat_results.zip"]
    assert len(archives) == 2
    assert len({row["run"] for row in archives}) == 2
    for row in archives:
        with ZipFile(row["path"]) as archive:
            config = json.loads(archive.read("reproducible_scripts/repro_config.json"))
            levels = config["mcp"]["percents"]
            assert levels == ([100] if row["current"] else [95])
            features = json.loads(archive.read("mcps_all.geojson"))["features"]
            assert {feature["properties"]["percent"] for feature in features} == set(levels)
    assert visible[2]["value"] == next(row["path"] for row in archives if row["current"])


def test_reactivation_restores_its_map_figures_download_and_session_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    name = "same-name.csv"
    upload(track(tmp_path, name, "Alpha", -122), "reactivate")
    alpha = analyze("reactivate")
    upload(track(tmp_path, name, "Beta", -119), "reactivate")
    beta = analyze("reactivate")
    alpha_reply = alpha[0][-1]["content"]
    run_id = alpha_reply.split("#movement-archive-")[-1].split(")")[0]
    alpha_archive = app._historical_archive(run_id, "reactivate")[1]["value"]
    assert app._historical_archive(run_id, "other-session")[1]["value"] is None
    alpha_raw = next(row["path"] for row in app._move_files_entries("reactivate")[0] if row["name"] == name)
    alpha_id = app._preview_dataset("reactivate", alpha_raw).id
    replacement = app._activate_dataset_from_files(alpha_id, "reactivate", [])
    assert 'data-name="Alpha"' in replacement[1]
    assert replacement[3]
    assert replacement[6]["value"] == alpha_archive
    assert archive_data(replacement[6]["value"])[:2] == ({"Alpha"}, {"Alpha"})
    assert archive_data(beta[2]["value"])[:2] == ({"Beta"}, {"Beta"})


def test_ambiguous_and_projected_uploads_wait_for_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    upload(track(tmp_path, "active.csv", "Active", -122), "projected")
    first = analyze("projected")[2]["value"]
    unresolved = tmp_path / "projected.csv"
    unresolved.write_text("easting,northing,animal_id\n500000,4982950.400226552,Projected\n500050,4983000,Projected\n")
    result = upload(unresolved, "projected")
    assert "Coordinate settings" in result[2]
    assert result[5] == result[6] == {"__type__": "update"}
    assert archive_data(first)[:2] == ({"Active"}, {"Active"})
    assert "Enter a CRS" in app.handle_upload_confirm("easting", "northing", "", "projected")
    assert 'data-name="Projected"' in app.handle_upload_confirm("easting", "northing", "EPSG:32610", "projected")
    coordinates = app.get_cached_df()[["longitude", "latitude"]].iloc[0].tolist()
    assert abs(coordinates[0] + 123) < 1e-10 and abs(coordinates[1] - 45) < 1e-10
    ambiguous = tmp_path / "ambiguous.csv"
    ambiguous.write_text("longitude,lon,latitude,animal_id\n-122,-119,45,A\n-122.1,-119.1,45.1,A\n")
    result = upload(ambiguous, "projected")
    assert "Coordinate settings" in result[2]
    assert result[5] == {"__type__": "update"}


def test_dbbmm_limits_contours_to_requested_levels(tmp_path, monkeypatch):
    from math import cos, sin

    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    source = tmp_path / "bridge.csv"
    times = pd.date_range("2025-07-01", periods=70, freq="30min", tz="UTC")
    pd.DataFrame({
        "longitude": [-123 + .004 * cos(i * .19) for i in range(70)],
        "latitude": [45 + .003 * sin(i * .17) for i in range(70)],
        "timestamp": [stamp.isoformat() for stamp in times],
        "animal_id": "Bridge",
    }).to_csv(source, index=False)
    upload(source, "bridge")
    result = list(app.handle_chat([], "dbbmm 50,95 res=75 buf=600 subs=15", "bridge", []))[-1]
    with ZipFile(result[2]["value"]) as archive:
        features = json.loads(archive.read("dbbmms_all.geojson"))["features"]
        assert {feature["properties"]["percent"] for feature in features} == {50, 95}
        params = json.loads(archive.read("reproducible_scripts/repro_config.json"))["dbbmm"]["params"]
        assert (params["raster_resolution_m"], params["buffer_m"], params["n_substeps"]) == (75, 600, 15)
        assert "home_range_areas_chart.png" in archive.namelist()
