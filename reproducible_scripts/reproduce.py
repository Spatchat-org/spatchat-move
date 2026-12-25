"""Replay the actual application estimators using the bundled standardized input."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

import methods
from movement_science import ensure_area_chart, run_home_range, run_movement_analyses
import storage


ROOT = Path(__file__).resolve().parent
# Keep the bundled ctmm_py directory at the historical archive location.
methods.__path__.append(str(ROOT))

HOME_RANGE = ("mcp", "kde", "akde", "locoh", "dbbmm")
MOVEMENT = ("displacement", "step_lengths", "turning_angles", "autocorrelation", "hmm")


def configured_params(method, config):
    if method == "kde":
        from methods.kde import KDEParams
        return KDEParams(**config)
    if method == "akde":
        from methods.akde import AKDEParams
        return AKDEParams(**config)
    if method == "locoh":
        from methods.locoh import LoCoHParams
        return LoCoHParams(**config)
    if method == "dbbmm":
        from methods.dbbmm import DBBMMParams
        return DBBMMParams(**config)
    return None


def read_input(path):
    frame = pd.read_csv(path, dtype={"animal_id": str}, float_precision="round_trip", keep_default_na=False)
    if "timestamp" in frame:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce", format="mixed")
    return frame


def execute(frame, config, output, method=None):
    output.mkdir(parents=True, exist_ok=True)
    storage.set_output_dir(str(output))
    storage.set_repro_manifest(config)
    for name in HOME_RANGE:
        settings = config[name]
        if (method is None or method == name) and (settings.get("percents") or settings.get("requested")):
            run_home_range(name, frame, settings.get("percents", []), configured_params(name, settings.get("params", {})))
    requests = config["movement"]
    run_movement_analyses(frame, {**requests, **{name: requests[name] and method in (None, name) for name in MOVEMENT}},
                          str(output))


def main(method=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "input_data.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "repro_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced_outputs")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    storage.set_current_session("reproduce")
    output = args.output.resolve()
    execute(read_input(args.input), json.loads(args.config.read_bytes()), output, method)
    storage.write_analysis_assets()
    ensure_area_chart(str(output))
    print(f"Reproduced outputs written to {output}")


if __name__ == "__main__":
    main()
