from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from zipfile import ZipFile
import json
import re

import app
from methods import mcp
from test_release_state import room, upload, reactivate
from test_release_reproduction import timed_track


def message(sid, prompt, history=None):
    return list(app._handle_chat_ui(history or [], prompt, sid, []))[-1]


def saved(reply, sid):
    token = re.findall(r"movement-archive-([a-f0-9]+)", str(reply[0]))[-1]
    return Path(app._historical_archive(token, sid)[1]["value"])


def members(path):
    with ZipFile(path) as archive:
        return set(archive.namelist())


def test_successive_methods_and_levels_survive_reactivation(room):
    sid = "cumulative-tracks"
    alpha = upload(room, "a.csv", "Alpha", sid)
    initial = message(sid, "mcp 100")
    first = saved(initial, sid)
    original_bytes = first.read_bytes()
    followup = message(sid, "95%", initial[0])
    assert "MCP 100%" in followup[1]["value"] and "MCP 95%" in followup[1]["value"]
    kde = message(sid, "kde 50,95 bw=100m", followup[0])
    last = message(sid, "step lengths", kde[0])
    assert "MCP 100%" in last[1]["value"] and "KDE 50% Contour" in last[1]["value"]
    aggregate = Path(last[2]["value"])
    assert {"mcps_all.geojson", "kdes_all.geojson", "home_range_areas_chart.png",
            "movement_analysis/step_lengths.csv", "cumulative.json"} <= members(aggregate)
    assert first.read_bytes() == original_bytes
    assert "kdes_all.geojson" not in members(saved(last, sid))
    upload(room, "b.csv", "Beta", sid)
    restored = reactivate(alpha, sid)
    assert restored[6]["value"] == str(aggregate)
    assert "MCP 100%" in restored[1]
    assert restored[3] == last[5]


def test_reversed_concurrent_runs_publish_both_levels(room, monkeypatch):
    sid = "cumulative-concurrent"
    alpha = upload(room, "a.csv", "Alpha", sid)
    entered, release = Event(), Event()
    compute = mcp.add_mcps

    def hold(frame, levels):
        if levels == [95]:
            entered.set()
            assert release.wait(15)
        return compute(frame, levels)

    monkeypatch.setattr(mcp, "add_mcps", hold)
    with ThreadPoolExecutor() as pool:
        first = pool.submit(message, sid, "mcp 95")
        try:
            assert entered.wait(15)
            newest = message(sid, "mcp 100")
        finally:
            release.set()
        combined = first.result(timeout=20)
    assert alpha.result.archive == str(saved(newest, sid))
    assert reactivate(alpha, sid)[6]["value"] == combined[2]["value"]
    with ZipFile(combined[2]["value"]) as archive:
        records = json.loads(archive.read("mcps_all.geojson"))["features"]
        assert {f["properties"]["percent"] for f in records} == {95, 100}
        assert len([name for name in archive.namelist() if name.startswith("runs/")]) == 2


def test_level_followup_inherits_settings_and_keeps_conflicting_runs(room):
    sid = "cumulative-variants"
    upload(room, "methods.csv", "Track", sid)
    first = message(sid, "kde 50 bw=90m gres=30m kernel=epanechnikov")
    change = message(sid, "kde 50 bw=135m gres=35m kernel=gaussian", first[0])
    followup = message(sid, "95%", change[0])
    older = Path(saved(first, sid))
    latest = Path(saved(followup, sid))
    with ZipFile(older) as archive:
        assert json.loads(archive.read("reproducible_scripts/repro_config.json"))["kde"]["params"]["bandwidth_m"] == 90
    with ZipFile(latest) as archive:
        config = json.loads(archive.read("reproducible_scripts/repro_config.json"))["kde"]
        assert config["percents"] == [95]
        assert config["params"]["bandwidth_m"] == 135
        assert config["params"]["grid_res_m"] == 35
    with ZipFile(followup[2]["value"]) as archive:
        manifest = json.loads(archive.read("cumulative.json"))
        assert [row["settings"]["kde"]["params"]["bandwidth_m"] for row in manifest["runs"]] == [90, 135, 135]
        assert len({run_id for run_id in manifest["output_runs"]["kde"].values()}) == 2
        assert all(archive.read(row["archive"]) for row in manifest["runs"])


def test_cumulative_export_replays_all_methods_and_published_outputs(timed_track):
    import os
    import subprocess
    import sys

    sid = "full-method-sequence"
    history = app._handle_upload_initial_ui(str(timed_track), [], sid, [])[0]
    for prompt in ("mcp 100", "95%", "kde 50,95 bw=105m", "akde 50,95 model=ou gres=50m",
                   "locoh k=10 isopleths=50,95", "dbbmm 50,95 res=75 buf=600 subs=15", "movement analysis"):
        response = message(sid, prompt, history)
        history = response[0]
        assert response[2].get("value"), history
    bundle = timed_track.parent / "cumulative"
    with ZipFile(response[2]["value"]) as archive:
        archive.extractall(bundle)
    expected = {"mcps_all.geojson", "kdes_all.geojson", "akdes_all.geojson", "locoh_envelopes_all.geojson",
                "dbbmms_all.geojson", "dbbmm_Synthetic.tif", "movement_analysis/hmm_behavior_states.csv",
                "home_range_areas.csv", "home_range_areas_chart.png", "cumulative.json"}
    assert all((bundle / name).is_file() for name in expected)
    assert all(keyword in response[1]["value"] for keyword in ("MCP 100%", "KDE 95%", "AKDE 95%", "LoCoH", "dBBMM"))
    scripts = bundle / "reproducible_scripts"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cwd = timed_track.parent / "clean-cumulative"
    cwd.mkdir()
    result = subprocess.run([sys.executable, str(scripts / "reproduce_cumulative.py")], cwd=cwd, env=env,
                            capture_output=True, text=True, timeout=100)
    assert result.returncode == 0, result.stdout + result.stderr
    regenerated = scripts / "reproduced_outputs"
    compare_cumulative(bundle, regenerated, expected)
    for index in bundle.glob("*_index.json"):
        check_portable_members(json.loads(index.read_bytes()), bundle)


def check_portable_members(contents, bundle):
    if isinstance(contents, dict):
        for key, value in contents.items():
            if key in {"geojson", "ci_geojson", "geotiff", "variogram_plot"} and value:
                member = Path(value)
                assert not member.is_absolute() and (bundle / member).is_file(), value
            else:
                check_portable_members(value, bundle)
    elif isinstance(contents, list):
        for item in contents:
            check_portable_members(item, bundle)


def compare_cumulative(bundle, regenerated, names):
    from shapely.geometry import shape
    import pandas as pd

    for name in names:
        original = bundle / name
        replay = regenerated / name
        if name.endswith(".geojson"):
            first = json.loads(original.read_bytes())["features"]
            again = json.loads(replay.read_bytes())["features"]
            assert len(first) == len(again)
            for a, b in zip(first, again):
                assert a["properties"]["animal_id"] == b["properties"]["animal_id"]
                assert shape(a["geometry"]).hausdorff_distance(shape(b["geometry"])) < 1e-8
        elif name.endswith(".csv"):
            pd.testing.assert_frame_equal(pd.read_csv(original), pd.read_csv(replay), rtol=1e-7)
        elif name.endswith(".tif"):
            import numpy as np
            import rasterio
            with rasterio.open(original) as before, rasterio.open(replay) as after:
                assert before.crs == after.crs and before.transform.almost_equals(after.transform)
                np.testing.assert_allclose(before.read(), after.read(), rtol=1e-6, atol=1e-12)
        else:
            assert original.read_bytes() == replay.read_bytes()
