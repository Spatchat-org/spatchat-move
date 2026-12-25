from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

import app
from methods import mcp


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    return tmp_path


def upload(room, name, animal, sid):
    path = room / name
    path.write_text(
        "longitude,latitude,animal_id,timestamp\n"
        + "".join(f"{-122 + x / 100},{45 + y / 100},{animal},2025-01-01T0{i}:00:00Z\n"
                  for i, (x, y) in enumerate([(0, 0), (2, 10), (5, 1), (10, 15), (15, 5)]))
    )
    app._handle_upload_initial_ui(str(path), [], sid, [])
    return app._workspace(sid).active


def reactivate(dataset, sid):
    return app._activate_dataset_from_files(dataset.id, sid, [])


def run(sid, prompt, history=None):
    return list(app.handle_chat(history or [], prompt, sid, []))[-1]


def hold(monkeypatch, levels):
    entered, release = Event(), Event()
    real = mcp.add_mcps

    def paused(frame, requested):
        if list(requested) == levels:
            entered.set()
            assert release.wait(15)
        return real(frame, requested)

    monkeypatch.setattr(mcp, "add_mcps", paused)
    return entered, release


def test_return_to_dataset_before_its_analysis_finishes(room, monkeypatch):
    sid = "return-to-dataset"
    a = upload(room, "a.csv", "Alpha", sid)
    original = run(sid, "mcp 95")[2]["value"]
    entered, release = hold(monkeypatch, [100])
    with ThreadPoolExecutor() as pool:
        future = pool.submit(run, sid, "mcp 100")
        try:
            assert entered.wait(15)
            upload(room, "b.csv", "Beta", sid)
            assert reactivate(a, sid)[6]["value"] == original
            assert reactivate(a, sid)[6]["value"] == original
        finally:
            release.set()
        result = future.result(timeout=20)
    assert result[2]["value"] == a.result.archive
    assert a.current_run in result[1]["value"]
    assert result[5]
    assert reactivate(a, sid)[6]["value"] == app._published_result(a)[2]["value"]


def test_removing_inactive_archive_clears_marker(room):
    sid = "removed-inactive-archive"
    a = upload(room, "a.csv", "Alpha", sid)
    archive = run(sid, "mcp 95")[2]["value"]
    run_id = a.current_run
    upload(room, "b.csv", "Beta", sid)
    app._move_files_remove([[True]], [archive], [], sid)
    restored = reactivate(a, sid)
    assert not restored[6]["visible"]
    assert "data-movement-result=" not in restored[1]
    assert restored[3]
    assert app._historical_archive(run_id, sid)[1]["value"] is None


@pytest.mark.parametrize("crs", ["EPSG:32610", "invalid"])
def test_confirmation_cannot_restore_cleared_chat(room, monkeypatch, crs):
    sid = f"confirm-after-clear-{crs}"
    path = room / "projected.csv"
    path.write_text("x,y\n500000,4982950\n500050,4983000\n")
    app._handle_upload_initial_ui(str(path), [], sid, [])
    entered, release = Event(), Event()
    real = app.handle_upload_confirm

    def paused(*args):
        entered.set()
        assert release.wait(15)
        return real(*args)

    monkeypatch.setattr(app, "handle_upload_confirm", paused)
    incoming = [{"role": "system", "metadata": {"title": "movement:0:none:mobile"}},
                {"role": "assistant", "content": "already-cleared sentinel"}]
    with ThreadPoolExecutor() as pool:
        future = pool.submit(app._confirm_and_hint_ui, "x", "y", crs, incoming, sid)
        try:
            assert entered.wait(15)
            assert app._clear_conversation(sid) == []
        finally:
            release.set()
        confirmed = future.result(timeout=20)
    assert confirmed[0] == {"__type__": "update"}
    assert bool(app._workspace(sid).active) == (crs == "EPSG:32610")


@pytest.mark.parametrize("expire", [False, True])
def test_disappearing_dataset_cannot_publish_success(room, monkeypatch, expire):
    sid = f"retire-{expire}"
    dataset = upload(room, "gone.csv", "Gone", sid)
    entered, release = hold(monkeypatch, [100])
    with ThreadPoolExecutor() as pool:
        future = pool.submit(lambda: list(app.handle_chat([], "mcp 100", sid, [])))
        try:
            assert entered.wait(15)
            if expire:
                app._cleanup_session_resources(sid)
            else:
                app._move_files_remove([[True]], [str(dataset.path)], [], sid)
        finally:
            release.set()
        updates = future.result(timeout=20)
    assert not any("calculated" in str(u[0]) for u in updates)
    assert not list((room / "sessions" / sid).rglob("*.zip"))
    if expire:
        assert sid not in app._WORKSPACES
        assert not (room / "sessions" / sid).exists()


def test_failed_newest_run_leaves_earlier_success_current(room, monkeypatch):
    sid = "failed-latest"
    dataset = upload(room, "a.csv", "Alpha", sid)
    entered, release = Event(), Event()
    real = mcp.add_mcps

    def pause_or_fail(frame, levels):
        if levels == [95]:
            raise ValueError("deliberate estimator failure")
        entered.set()
        assert release.wait(15)
        return real(frame, levels)

    monkeypatch.setattr(mcp, "add_mcps", pause_or_fail)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(run, sid, "mcp 100")
        try:
            assert entered.wait(15)
            assert "deliberate estimator failure" in str(run(sid, "mcp 95")[0])
        finally:
            release.set()
        finished = future.result(timeout=20)
    assert dataset.current_run
    assert reactivate(dataset, sid)[6]["value"] == finished[2]["value"]


def test_same_raw_file_has_distinct_version_rows(room):
    sid = "metadata-versions"
    original = upload(room, "a.csv", "Alpha", sid)
    run(sid, "no timestamp")
    corrected = app._workspace(sid).active
    assert corrected.id != original.id
    rows = app._move_files_entries(sid)[0]
    assert {row["dataset"] for row in rows} == {original.id, corrected.id}
    for dataset, expect_timestamp in ((original, True), (corrected, False)):
        reactivate(dataset, sid)
        selected = app._preview_dataset(sid, str(dataset.path), dataset.id)
        assert ("timestamp" in selected.frame.columns) == expect_timestamp


def test_offline_api_keeps_the_confirm_and_dataset_switch_shapes():
    endpoints = app.demo.get_api_info()["named_endpoints"]
    expected = {"_confirm_and_hint_ui": (4, 3), "_switch_dataset": (2, 5),
                "_handle_upload_initial_ui": (2, 8), "_handle_chat_ui": (2, 5)}
    for method, shape in expected.items():
        endpoint = endpoints[f"/{method}"]
        assert (len(endpoint["parameters"]), len(endpoint["returns"])) == shape


def test_reconnect_with_transport_hash_preserves_workspace(room, monkeypatch):
    sid = "reconnected-browser"
    upload(room, "track.csv", "Track", sid)
    workspace = app._workspace(sid)
    scheduled = []

    class Timer:
        def __init__(self, _delay, callback, args):
            self.callback, self.args = callback, args

        def start(self):
            scheduled.append(self)

    monkeypatch.setattr(app, "_current_gradio_session_hash", lambda: "synthetic-visitor")
    monkeypatch.setattr(app.threading, "Timer", Timer)
    app._activate_session(sid)
    app._cleanup_current_browser_session()
    assert app._activate_session(None) == sid
    for timer in scheduled:
        timer.callback(*timer.args)
    assert app._workspace(sid) is workspace
    assert workspace.active.path.is_file()
