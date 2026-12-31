"""Regenerate a combined publication with its recorded per-run settings."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from reproduce import execute, read_input
from movement_cumulative import write_cumulative_outputs
from movement_science import ensure_area_chart
from movement_workspace import Dataset, Run
import storage


def main():
    root = Path(__file__).resolve().parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "reproduced_outputs")
    output = parser.parse_args().output.resolve()
    if output.exists():
        if any(output.iterdir()):
            parser.error("Choose an empty output directory")
        output.rmdir()
    config = json.loads((root.parent / "cumulative.json").read_bytes())
    frame = read_input(root / "input_data.csv")
    dataset = Dataset(Path(config["dataset_filename"]), frame, "", id=config["dataset_id"])
    runs = []
    with TemporaryDirectory(prefix="movement-reproduce-") as directory:
        for seq, source in enumerate(config["runs"], start=1):
            run_id = source["id"]
            if len(run_id) != 32 or any(letter not in "0123456789abcdef" for letter in run_id):
                raise ValueError("Invalid saved analysis identifier")
            run = Run(Path(directory) / run_id, id=run_id, sequence=seq)
            if source.get("archive"):
                run.archive = str(root.parent / "runs" / f"{run_id}.zip")
            storage.set_current_session(run_id)
            try:
                execute(frame, source["settings"], run.root)
                run.science = storage.analysis_results()
                runs.append(run)
            finally:
                storage.delete_session(run_id)
        write_cumulative_outputs(output, runs, dataset)
        ensure_area_chart(str(output))
    print(f"Reproduced cumulative outputs written to {output}")


if __name__ == "__main__":
    main()
