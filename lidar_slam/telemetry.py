"""Dependency-light per-tick telemetry and episode summaries."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


def wrapped_heading_error(estimated_theta: float, true_theta: float) -> float:
    """Return the absolute shortest angular difference in radians."""
    difference = estimated_theta - true_theta
    return abs(float(np.arctan2(np.sin(difference), np.cos(difference))))


@dataclass
class TelemetryRecord:
    step: int
    sim_time_s: float
    true_x: float
    true_y: float
    true_theta: float
    est_x: float
    est_y: float
    est_theta: float
    odom_x: float
    odom_y: float
    odom_theta: float
    ate_pos_m: float
    ate_heading_rad: float
    odom_drift_m: float
    icp_converged: bool
    icp_iterations: int
    icp_mse: float
    icp_inliers: int
    icp_latency_ms: float
    grid_update_latency_ms: float
    dstar_modified_cells: int
    dstar_expanded_nodes: int
    dstar_replan_latency_ms: float
    dstar_path_length_m: float
    dwa_cmd_v: float
    dwa_cmd_omega: float
    dwa_control_latency_ms: float
    total_tick_latency_ms: float
    obstacle_injected: bool


class TelemetryLogger:
    """Buffers records and exports CSV and JSON without pandas dependencies."""

    def __init__(self) -> None:
        self.records: list[TelemetryRecord] = []
        self.goal_reached = False
        self.collision_occurred = False

    def record(self, entry: TelemetryRecord) -> None:
        self.records.append(entry)

    def set_episode_status(self, *, goal_reached: bool, collision_occurred: bool) -> None:
        self.goal_reached = bool(goal_reached)
        self.collision_occurred = bool(collision_occurred)

    def export_csv(self, filepath: str | Path) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(TelemetryRecord.__dataclass_fields__)
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(asdict(entry) for entry in self.records)
        return path

    def compute_summary(self) -> dict[str, Any]:
        records = self.records
        ate = np.asarray([entry.ate_pos_m for entry in records], dtype=np.float64)
        summary: dict[str, Any] = {
            "total_steps": len(records),
            "goal_reached": self.goal_reached,
            "collision_occurred": self.collision_occurred,
            "rmse_ate_pos_m": float(np.sqrt(np.mean(ate * ate))) if ate.size else 0.0,
            "max_ate_pos_m": float(np.max(ate)) if ate.size else 0.0,
            "final_odom_drift_m": records[-1].odom_drift_m if records else 0.0,
            "final_slam_error_m": records[-1].ate_pos_m if records else 0.0,
            "icp_convergence_rate": (
                float(np.mean([entry.icp_converged for entry in records])) if records else 0.0
            ),
        }
        latency_fields = {
            "icp": "icp_latency_ms",
            "grid_update": "grid_update_latency_ms",
            "dstar_replan": "dstar_replan_latency_ms",
            "dwa_control": "dwa_control_latency_ms",
            "total_tick": "total_tick_latency_ms",
        }
        for label, field in latency_fields.items():
            values = np.asarray([getattr(entry, field) for entry in records], dtype=np.float64)
            summary[f"mean_{label}_latency_ms"] = float(np.mean(values)) if values.size else 0.0
            summary[f"p99_{label}_latency_ms"] = (
                float(np.percentile(values, 99)) if values.size else 0.0
            )
        mean_total = summary["mean_total_tick_latency_ms"]
        summary["control_loop_frequency_hz"] = 1000.0 / mean_total if mean_total > 0.0 else 0.0
        injected = next((entry for entry in records if entry.obstacle_injected), None)
        summary["obstacle_injection_step"] = injected.step if injected is not None else None
        summary["dstar_replan_latency_at_injection_ms"] = (
            injected.dstar_replan_latency_ms if injected is not None else None
        )
        summary["max_dstar_replan_latency_ms"] = (
            max((entry.dstar_replan_latency_ms for entry in records), default=0.0)
        )
        summary["max_dstar_replan_latency_step"] = (
            max(records, key=lambda entry: entry.dstar_replan_latency_ms).step if records else None
        )
        summary["mean_dstar_expanded_nodes"] = (
            float(np.mean([entry.dstar_expanded_nodes for entry in records])) if records else 0.0
        )
        summary["max_dstar_expanded_nodes"] = (
            max((entry.dstar_expanded_nodes for entry in records), default=0)
        )
        return summary

    def export_summary_json(self, filepath: str | Path) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output:
            json.dump(self.compute_summary(), output, indent=2, sort_keys=True)
            output.write("\n")
        return path

    def print_summary_table(self) -> None:
        summary = self.compute_summary()
        rows = [
            ("Steps / goal / collision", f"{summary['total_steps']} / {summary['goal_reached']} / {summary['collision_occurred']}"),
            ("SLAM RMSE ATE", f"{summary['rmse_ate_pos_m']:.4f} m"),
            ("Peak position error", f"{summary['max_ate_pos_m']:.4f} m"),
            ("Final odometry drift", f"{summary['final_odom_drift_m']:.4f} m"),
            ("Final SLAM error", f"{summary['final_slam_error_m']:.4f} m"),
            ("ICP convergence", f"{summary['icp_convergence_rate']:.1%}"),
            ("ICP latency P99", f"{summary['p99_icp_latency_ms']:.3f} ms"),
            ("Grid update P99", f"{summary['p99_grid_update_latency_ms']:.3f} ms"),
            ("D* Lite replan P99", f"{summary['p99_dstar_replan_latency_ms']:.3f} ms"),
            (
                "D* Lite replan at injection",
                f"step {summary['obstacle_injection_step']}: "
                f"{summary['dstar_replan_latency_at_injection_ms']} ms",
            ),
            ("D* Lite max nodes expanded", f"{summary['max_dstar_expanded_nodes']}"),
            ("D* Lite max replan", f"{summary['max_dstar_replan_latency_ms']:.3f} ms at step {summary['max_dstar_replan_latency_step']}"),
            ("DWA control P99", f"{summary['p99_dwa_control_latency_ms']:.3f} ms"),
            ("Total tick P99", f"{summary['p99_total_tick_latency_ms']:.3f} ms"),
            ("Mean control rate", f"{summary['control_loop_frequency_hz']:.1f} Hz"),
        ]
        width = max(len(label) for label, _ in rows)
        print("\nTelemetry Summary")
        print("-" * (width + 30))
        for label, value in rows:
            print(f"{label:<{width}} : {value}")

