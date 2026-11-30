"""Generate an engineering dashboard PNG from a run_benchmark telemetry CSV."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lidar-slam-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CSV = Path("telemetry_logs/run_seed42.csv")


def read_telemetry(path: Path) -> dict[str, np.ndarray]:
    """Read the numeric and boolean columns needed by the four panels."""
    if not path.is_file():
        raise FileNotFoundError(f"Telemetry CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"Telemetry CSV contains no records: {path}")

    numeric_columns = (
        "step",
        "sim_time_s",
        "ate_pos_m",
        "odom_drift_m",
        "icp_latency_ms",
        "grid_update_latency_ms",
        "dstar_replan_latency_ms",
        "dwa_control_latency_ms",
        "total_tick_latency_ms",
        "dstar_modified_cells",
        "dstar_expanded_nodes",
    )
    values = {
        column: np.asarray([float(row[column]) for row in rows], dtype=np.float64)
        for column in numeric_columns
    }
    values["icp_converged"] = np.asarray(
        [row["icp_converged"].strip().lower() == "true" for row in rows], dtype=np.float64
    )
    values["obstacle_injected"] = np.asarray(
        [row["obstacle_injected"].strip().lower() == "true" for row in rows], dtype=bool
    )
    return values


def make_plot(csv_path: Path, output_path: Path) -> Path:
    data = read_telemetry(csv_path)
    t = data["sim_time_s"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex="col", constrained_layout=True)
    fig.suptitle(f"SLAM & Navigation Telemetry — {csv_path.name}", fontsize=16, weight="bold")

    # 1. Absolute trajectory error compared with the raw odometry baseline.
    ax = axes[0, 0]
    ax.plot(t, data["ate_pos_m"], color="#0077b6", linewidth=1.8, label="SLAM ATE")
    ax.plot(t, data["odom_drift_m"], color="#e76f51", linewidth=1.5, label="Odometry drift")
    ax.set_title("Position Error")
    ax.set_ylabel("Error (m)")
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.28)

    # 2. Stage timings plus total tick duration.
    ax = axes[0, 1]
    latency_series = (
        ("ICP", "icp_latency_ms", "#264653"),
        ("Grid update", "grid_update_latency_ms", "#2a9d8f"),
        ("D* Lite replan", "dstar_replan_latency_ms", "#e9c46a"),
        ("DWA control", "dwa_control_latency_ms", "#f4a261"),
        ("Total tick", "total_tick_latency_ms", "#d62828"),
    )
    for label, column, color in latency_series:
        ax.plot(t, data[column], linewidth=1.2 if label != "Total tick" else 1.8,
                alpha=0.9, label=label, color=color)
    ax.set_title("Pipeline Latency")
    ax.set_ylabel("Latency (ms)")
    ax.set_yscale("symlog", linthresh=5.0)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.28)

    # 3. Per-tick ICP convergence, with a 10-tick rolling convergence rate.
    ax = axes[1, 0]
    converged = data["icp_converged"]
    ax.step(t, converged, where="post", color="#457b9d", alpha=0.42,
            linewidth=1.0, label="Converged (tick)")
    window = min(10, len(converged))
    rolling_rate = np.convolve(converged, np.ones(window) / window, mode="valid")
    rolling_time = t[window - 1 :]
    ax.plot(rolling_time, rolling_rate, color="#1d3557", linewidth=2.0,
            label=f"{window}-tick rolling rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("ICP Convergence")
    ax.set_ylabel("Convergence (0–1)")
    ax.set_xlabel("Simulation time (s)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.28)

    # 4. Replan latency spikes and changed-cell count, with injection markers.
    ax = axes[1, 1]
    ax.plot(t, data["dstar_replan_latency_ms"], color="#6a4c93", linewidth=1.4,
            label="Replan latency")
    injected = data["obstacle_injected"]
    for index in np.flatnonzero(injected):
        ax.axvline(t[index], color="#d00000", linestyle="--", linewidth=1.2,
                   label="Obstacle injected" if index == np.flatnonzero(injected)[0] else None)
    ax.set_title("D* Lite Replan Spikes")
    ax.set_ylabel("Latency (ms)")
    ax.set_xlabel("Simulation time (s)")
    ax.grid(True, alpha=0.28)
    ax2 = ax.twinx()
    ax2.scatter(t, data["dstar_modified_cells"], color="#ff9f1c", s=12,
                alpha=0.55, label="Modified cells")
    ax2.set_ylabel("Modified occupancy cells", color="#a65f00")
    ax2.tick_params(axis="y", colors="#a65f00")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=8)

    for ax in axes[:, 0]:
        ax.set_xlabel("Simulation time (s)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help=f"Input telemetry CSV (default: {DEFAULT_CSV})")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output PNG path (default: next to the CSV as <stem>_plot.png)")
    args = parser.parse_args()
    output = args.output or args.csv.with_name(f"{args.csv.stem}_plot.png")
    result = make_plot(args.csv, output)
    print(f"Saved telemetry plot: {result}")


if __name__ == "__main__":
    main()
