"""Assemble a dataset publication from completed, immutable analysis runs."""
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

from storage import write_results_at


LEVEL_METHODS = ("mcp", "kde", "akde")
ASSET_PATHS = {"geotiff", "geojson", "ci_geojson", "variogram_plot"}


def merge_results(runs):
    """Latest submitted result per estimator/level, plus exact run provenance."""
    merged = {f"{kind}_results": {} for kind in LEVEL_METHODS}
    merged.update(locoh_results=None, dbbmm_results={})
    manifests = {run.id: run.science["repro_manifest"] for run in runs}
    manifest = deepcopy(next(iter(manifests.values())))
    origins = {kind: {} for kind in (*LEVEL_METHODS, "locoh", "dbbmm", "movement")}
    for run in runs:
        state = run.science
        config = manifests[run.id]
        for kind in LEVEL_METHODS:
            key = f"{kind}_results"
            for animal, levels in state[key].items():
                merged[key].setdefault(animal, {}).update(levels)
            for level in config[kind]["percents"]:
                origins[kind][str(level)] = run.id
            if config[kind]["percents"]:
                manifest[kind] = {
                    **config[kind], "percents": sorted(map(int, origins[kind]))
                }
        for kind in ("locoh", "dbbmm"):
            key = f"{kind}_results"
            if state[key]:
                merged[key] = state[key]
                manifest[kind] = config[kind]
                origins[kind] = {"run": run.id}
        for method, used in config["movement"].items():
            if method == "states" or not used:
                continue
            origins["movement"][method] = run.id
            manifest["movement"][method] = True
            if method == "hmm":
                manifest["movement"]["states"] = config["movement"]["states"]
    merged["repro_manifest"] = manifest
    return merged, origins


def materialize_results(results, runs, output):
    """Give each referenced source file a portable path with collision-free names."""
    sources = {run.root.resolve(): run.id for run in runs}
    assigned = {}

    def copy_result(value, key=None):
        if isinstance(value, dict):
            return {k: copy_result(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [copy_result(item) for item in value]
        if is_dataclass(value):
            return replace(value, **{field.name: copy_result(getattr(value, field.name), field.name)
                                     for field in fields(value)})
        if key not in ASSET_PATHS or not isinstance(value, str) or not value:
            return value

        src = Path(value).resolve()
        if src in assigned:
            return assigned[src]
        if not src.is_file():
            return None
        owner = next((run_id for root, run_id in sources.items() if src.is_relative_to(root)), None)
        if owner is None:
            raise ValueError("Scientific asset is outside the completed run")
        dst = output / src.name
        if dst.exists():
            dst = output / f"{src.stem}_{owner[:12]}{src.suffix}"
        copyfile(src, dst)
        assigned[src] = str(dst)
        return str(dst)

    return copy_result(results)


def write_cumulative_outputs(output, runs, dataset):
    output.mkdir(parents=True)
    results, origins = merge_results(runs)
    results = materialize_results(results, runs, output)
    write_results_at(results, output)
    for run in runs:
        for file in (run.root / "movement_analysis").glob("*"):
            if file.is_file():
                (output / "movement_analysis").mkdir(exist_ok=True)
                copyfile(file, output / "movement_analysis" / file.name)
    (output / "cumulative.json").write_text(json.dumps({
        "dataset_id": dataset.id, "dataset_filename": dataset.path.name,
        "runs": [{
            "id": run.id,
            "archive": f"runs/{run.id}.zip" if run.archive and Path(run.archive).is_file() else None,
            "settings": run.science["repro_manifest"],
        } for run in runs],
        "output_runs": origins,
    }, indent=2) + "\n", encoding="utf-8")
    return results


def package_cumulative(output, runs):
    archive = output / "movement_cumulative.zip"
    pending = output / ".cumulative.tmp"
    with ZipFile(pending, "w", ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != pending:
                bundle.write(path, path.relative_to(output))
        for run in runs:
            if run.archive and Path(run.archive).is_file():
                bundle.write(run.archive, f"runs/{run.id}.zip", compress_type=0)
    pending.replace(archive)
    return str(archive)
