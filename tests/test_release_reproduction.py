from pathlib import Path
import json
import os
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import shape

import app


@pytest.fixture
def timed_track(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "SESSIONS_ROOT", str(tmp_path / "sessions"))
    i = np.arange(70)
    source = tmp_path / "telescope.csv"
    pd.DataFrame({
        "longitude": -123 + .004 * np.cos(i * .19) + .0006 * np.sin(i * 1.25),
        "latitude": 45 + .003 * np.sin(i * .17) + .0003 * np.cos(i * 1.93),
        "timestamp": pd.date_range("2025-07-01", periods=len(i), freq="30min", tz="UTC"),
        "animal_id": "Synthetic",
    }).to_csv(source, index=False)
    return source


CASES = [
    ("mcp", "mcp 50,95,100"), ("kde", "kde 50,95 bw=140m gres=30m kernel=epanechnikov"),
    ("akde", "akde 50,95 model=ou gres=50m"), ("akde", "akde 50,95 model=ouf gres=50m"),
    ("akde", "akde 50,95 model=auto gres=50m"),
    ("locoh", "locoh k=10 isopleths=50,95"), ("locoh", "locoh a=350 isopleths=50,95"),
    ("locoh", "locoh r=900 isopleths=50,95"), ("dbbmm", "dbbmm 50,95 res=75 buf=600 subs=15"),
    ("displacement", "displacement"), ("step_lengths", "step lengths"),
    ("turning_angles", "turning angles"), ("autocorrelation", "autocorrelation"),
    ("hmm", "hmm states=2"), ("hmm", "hmm states=4"), ("hmm", "hmm states=6"),
]


def inspect_json(path):
    def reject(constant):
        raise ValueError(f"Invalid JSON number: {constant}")
    return json.loads(path.read_bytes(), parse_constant=reject)


@pytest.mark.parametrize(("method", "prompt"), CASES)
def test_bundled_script_reproduces_app_outputs(timed_track, method, prompt):
    sid = timed_track.parent.name
    history = app._handle_upload_initial_ui(str(timed_track), [], sid, [])[0]
    output = list(app.handle_chat(history, prompt, sid, []))[-1]
    assert output[2].get("value"), output[0]
    extracted = timed_track.parent / "bundle"
    with ZipFile(output[2]["value"]) as archive:
        archive.extractall(extracted)

    scripts = extracted / "reproducible_scripts"
    runner = scripts / f"{method}_reproduce.txt"
    helper = scripts / "movement_common.py.txt"
    if helper.exists():
        helper.rename(scripts / "movement_common.py")
    python_script = runner.with_suffix(".py")
    runner.rename(python_script)
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    clean = timed_track.parent / "clean"
    clean.mkdir()
    process = subprocess.run([sys.executable, str(python_script)], cwd=clean, env=env,
                             capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stdout + process.stderr

    reproduced = scripts / "reproduced_outputs"
    for expected in extracted.rglob("*"):
        name = expected.relative_to(extracted)
        if not expected.is_file() or name.parts[0] == "reproducible_scripts" or expected.name == "analysis.json":
            continue
        actual = reproduced / name
        assert actual.is_file(), str(name)
        if expected.suffix == ".tif":
            with rasterio.open(expected) as expected_raster, rasterio.open(actual) as actual_raster:
                assert actual_raster.crs == expected_raster.crs
                assert actual_raster.transform.almost_equals(expected_raster.transform)
                assert actual_raster.shape == expected_raster.shape
                np.testing.assert_allclose(actual_raster.read(), expected_raster.read(), rtol=1e-6, atol=1e-12)
        elif expected.suffix == ".csv":
            pd.testing.assert_frame_equal(pd.read_csv(expected), pd.read_csv(actual), rtol=1e-7, atol=1e-10)
        elif expected.suffix == ".geojson":
            before, after = (inspect_json(p)["features"] for p in (expected, actual))
            assert len(before) == len(after)
            for a, b in zip(before, after):
                assert a["properties"].keys() == b["properties"].keys()
                for key, value in a["properties"].items():
                    assert b["properties"][key] == (pytest.approx(value, rel=1e-7) if isinstance(value, float) else value)
                assert shape(a["geometry"]).hausdorff_distance(shape(b["geometry"])) < 1e-8
        elif expected.suffix == ".json":
            assert inspect_json(actual) == inspect_json(expected)
        elif expected.suffix == ".png":
            from PIL import Image
            with Image.open(expected) as original, Image.open(actual) as regenerated:
                np.testing.assert_array_equal(np.asarray(original), np.asarray(regenerated))
