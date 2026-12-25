"""Package the same scientific runtime and parameters used to make the archive."""

from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil


HOME_RANGE_METHODS = ("mcp", "kde", "akde", "locoh", "dbbmm")
MOVEMENT_METHODS = ("displacement", "step_lengths", "turning_angles", "autocorrelation", "hmm")
SOURCE = Path(__file__).resolve().parent


def export_reproduction(output_dir, dataframe, manifest):
    target = Path(output_dir) / "reproducible_scripts"
    target.mkdir(exist_ok=True)
    dataframe.to_csv(target / "input_data.csv", index=False)
    (target / "repro_config.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    home_range = [name for name in HOME_RANGE_METHODS
                  if manifest[name].get("percents") or manifest[name].get("requested")]
    movement = [name for name in MOVEMENT_METHODS if manifest["movement"].get(name)]
    for name in ("storage.py", "movement_science.py"):
        shutil.copyfile(SOURCE / name, target / name)
    templates = SOURCE / "reproducible_scripts"
    for name in ("README.txt", "reproduce.py", *(f"{method}_reproduce.txt" for method in (*home_range, *movement))):
        shutil.copyfile(templates / name, target / name)
    methods = target / "methods"
    methods.mkdir(exist_ok=True)
    for name in ("__init__", *home_range):
        shutil.copyfile(SOURCE / "methods" / f"{name}.py", methods / f"{name}.py")
    if "akde" in home_range:
        shutil.copytree(SOURCE / "methods" / "ctmm_py", target / "ctmm_py",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    # movement_science imports the diagnostic functions for all archives; the modules are small.
    shutil.copytree(SOURCE / "movement_analysis", target / "movement_analysis",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
    dependencies = ("numpy", "pandas", "matplotlib", "scipy", "pyproj", "shapely", "scikit-learn",
                    "rasterio", "scikit-image", "affine")
    (target / "requirements.txt").write_text(
        f"# Python {platform.python_version()}\n" + "".join(f"{name}=={version(name)}\n" for name in dependencies),
        encoding="utf-8",
    )


def export_cumulative_runtime(output_dir, dataframe, runs):
    manifest = {name: {"percents": []} for name in HOME_RANGE_METHODS}
    manifest["movement"] = {}
    for run in runs:
        config = run.science["repro_manifest"]
        for name in HOME_RANGE_METHODS:
            if config[name].get("percents") or config[name].get("requested"):
                manifest[name] = config[name]
        manifest["movement"].update({name: value for name, value in config["movement"].items() if value})
    export_reproduction(output_dir, dataframe, manifest)
    target = Path(output_dir) / "reproducible_scripts"
    # A flat configuration cannot represent several different settings for one method.
    # The cumulative manifest is the execution plan for this archive. Retain the
    # conventional settings member for clients that open it directly.
    shutil.copyfile(Path(output_dir) / "cumulative.json", target / "repro_config.json")
    for script in target.glob("*_reproduce.txt"):
        script.unlink()
    for name in ("movement_cumulative.py", "movement_workspace.py"):
        shutil.copyfile(SOURCE / name, target / name)
    shutil.copyfile(SOURCE / "reproducible_scripts" / "reproduce_cumulative.py", target / "reproduce_cumulative.py")
    (target / "README.txt").write_text(
        "Run python reproduce_cumulative.py from the extracted bundle to regenerate the combined results.\n"
        "The runner reads cumulative.json and input_data.csv and replays each run's effective settings.\n"
        "The runs directory contains the available immutable individual analyses.\n"
        "The highest submitted successful run wins for duplicate animal/estimator/level keys.\n"
        "LoCoH and dBBMM keep the latest complete fit in the combined view.\n"
        "Use the requirements.txt versions and choose an empty output directory.\n",
        encoding="utf-8",
    )
