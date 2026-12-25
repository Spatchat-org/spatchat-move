"""Scientific execution and result charts shared by the room and offline replay."""

import os

import pandas as pd

import storage

from movement_analysis import (
    run_autocorrelation_analysis,
    run_displacement_analysis,
    run_hmm_state_analysis,
    run_step_length_analysis,
    run_turning_angle_analysis,
)

_ANIMAL_PALETTE = [
    "#fa6a98", "#e4572e", "#9b3dbf", "#f2a900", "#0891b2",
    "#d6336c", "#7c4a2d", "#475569", "#4f46e5", "#c2410c",
]


def run_home_range(method, frame, levels, params=None):
    if method == "mcp":
        from methods.mcp import add_mcps

        add_mcps(frame, levels)
    elif method == "kde":
        from methods.kde import add_kdes

        add_kdes(frame, levels, params=params)
    elif method == "akde":
        from methods.akde import add_akdes

        add_akdes(frame, levels, params=params)
    elif method == "locoh":
        from methods.locoh import compute_locoh

        track = frame.rename(columns={"longitude": "lon", "latitude": "lat"})
        result = compute_locoh(df=track, id_col="animal_id", x_col="lon", y_col="lat", params=params)
        storage.set_locoh_results(result)
        return result
    elif method == "dbbmm":
        from methods.dbbmm import compute_dbbmm

        result = compute_dbbmm(df=frame, id_col="animal_id", x_col="longitude", y_col="latitude",
                               ts_col="timestamp", params=params, outputs_dir=storage.get_output_dir())
        storage.set_dbbmm_results(result)
        return result
    else:
        raise ValueError(f"Unknown home-range method: {method}")


def run_movement_analyses(df: pd.DataFrame, requests: dict, output_dir: str) -> list[str]:
    msgs = []
    if requests.get("displacement"):
        res = run_displacement_analysis(df, output_dir)
        msgs.append(res["message"])
    if requests.get("step_lengths"):
        res = run_step_length_analysis(df, output_dir)
        msgs.append(res["message"])
    if requests.get("turning_angles"):
        res = run_turning_angle_analysis(df, output_dir)
        msgs.append(res["message"])
    if requests.get("autocorrelation"):
        res = run_autocorrelation_analysis(df, output_dir)
        msgs.append(res["message"])
    if requests.get("hmm"):
        res = run_hmm_state_analysis(df, output_dir, n_states=int(requests.get("states", 3)))
        msgs.append(res["message"])
    return msgs


def ensure_area_chart(output_dir: str) -> str | None:
    """Bar chart of home_range_areas.csv (area per animal, one bar per estimator), rebuilt when the table changes."""
    csv_path = os.path.join(output_dir, "home_range_areas.csv")
    png_path = os.path.join(output_dir, "home_range_areas_chart.png")
    if not os.path.isfile(csv_path):
        return None
    try:
        if os.path.isfile(png_path) and os.path.getmtime(png_path) >= os.path.getmtime(csv_path):
            return png_path
        import matplotlib.pyplot as plt

        df = pd.read_csv(csv_path)
        if not {"animal_id", "type", "area_km2"}.issubset(df.columns) or df.empty:
            return None
        animals = list(dict.fromkeys(df["animal_id"].astype(str)))
        kinds = list(dict.fromkeys(df["type"].astype(str)))
        width = 0.8 / max(1, len(kinds))
        fig, ax = plt.subplots(figsize=(max(5.5, 0.55 * len(animals) * len(kinds) + 3), 4.2))
        for i, kind in enumerate(kinds):
            sub = df[df["type"].astype(str) == kind].assign(animal_id=lambda d: d["animal_id"].astype(str)).set_index("animal_id")
            vals = [float(sub["area_km2"].get(a, float("nan"))) for a in animals]
            xs = [j - 0.4 + width * (i + 0.5) for j in range(len(animals))]
            yerr = None
            if {"ci_low_km2", "ci_high_km2"}.issubset(sub.columns):
                lo = [vals[j] - float(sub["ci_low_km2"].get(a, float("nan"))) for j, a in enumerate(animals)]
                hi = [float(sub["ci_high_km2"].get(a, float("nan"))) - vals[j] for j, a in enumerate(animals)]
                if not all(pd.isna(v) for v in lo + hi):
                    yerr = [[0 if pd.isna(v) else v for v in lo], [0 if pd.isna(v) else v for v in hi]]
            ax.bar(xs, vals, width, label=kind, color=_ANIMAL_PALETTE[i % len(_ANIMAL_PALETTE)], yerr=yerr, capsize=3)
        ax.set_xticks(range(len(animals)))
        ax.set_xticklabels(animals, rotation=30 if len(animals) > 4 else 0, ha="right" if len(animals) > 4 else "center")
        ax.set_ylabel("Area (km²)")
        ax.set_title("Home range area by animal and estimator")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(png_path, dpi=130)
        plt.close(fig)
        return png_path
    except Exception as exc:  # a chart is a bonus: never break the Plots tab over it
        print("[move] could not draw the home-range chart:", exc)
        return None
