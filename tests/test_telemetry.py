import csv
import json
import math

import pytest

from lidar_slam import TelemetryLogger, TelemetryRecord, wrapped_heading_error
from lidar_slam.run_benchmark import run_benchmark


def make_record(step: int, ate: float, odom_drift: float) -> TelemetryRecord:
    return TelemetryRecord(
        step=step,
        sim_time_s=step * 0.05,
        true_x=0.0,
        true_y=0.0,
        true_theta=-3.10,
        est_x=ate,
        est_y=0.0,
        est_theta=3.10,
        odom_x=odom_drift,
        odom_y=0.0,
        odom_theta=-3.10,
        ate_pos_m=ate,
        ate_heading_rad=wrapped_heading_error(3.10, -3.10),
        odom_drift_m=odom_drift,
        icp_converged=step > 0,
        icp_iterations=5,
        icp_mse=0.001,
        icp_inliers=100,
        icp_latency_ms=0.2,
        grid_update_latency_ms=0.3,
        dstar_modified_cells=2,
        dstar_expanded_nodes=10,
        dstar_replan_latency_ms=0.4,
        dstar_path_length_m=4.0,
        dwa_cmd_v=0.2,
        dwa_cmd_omega=0.1,
        dwa_control_latency_ms=0.5,
        total_tick_latency_ms=1.5,
        obstacle_injected=False,
    )


def test_heading_error_wraps_across_pi_boundary() -> None:
    assert wrapped_heading_error(3.10, -3.10) == pytest.approx(0.0831853, abs=1e-5)


def test_csv_and_json_round_trip_and_summary_metrics(tmp_path) -> None:
    logger = TelemetryLogger()
    logger.record(make_record(0, 0.1, 0.2))
    logger.record(make_record(1, 0.3, 0.4))
    logger.set_episode_status(goal_reached=True, collision_occurred=False)
    csv_path = logger.export_csv(tmp_path / "nested" / "telemetry.csv")
    json_path = logger.export_summary_json(tmp_path / "nested" / "summary.json")

    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        assert len(reader.fieldnames) == len(TelemetryRecord.__dataclass_fields__)
    assert len(rows) == 2
    assert rows[0]["step"] == "0"
    assert rows[0]["icp_converged"] == "False"

    with json_path.open(encoding="utf-8") as source:
        summary = json.load(source)
    assert summary["total_steps"] == 2
    assert summary["goal_reached"] is True
    assert summary["collision_occurred"] is False
    assert summary["rmse_ate_pos_m"] == pytest.approx(math.sqrt((0.1**2 + 0.3**2) / 2))
    assert summary["max_ate_pos_m"] == pytest.approx(0.3)
    assert summary["final_odom_drift_m"] == pytest.approx(0.4)
    assert summary["final_slam_error_m"] == pytest.approx(0.3)
    assert summary["control_loop_frequency_hz"] == pytest.approx(1000.0 / 1.5)


def test_headless_benchmark_exports_and_detects_scripted_obstacle(tmp_path) -> None:
    logger, csv_path, json_path = run_benchmark(
        steps=50,
        dt=0.05,
        seed=42,
        inject_obstacle_step=25,
        out_dir=tmp_path,
    )

    assert csv_path.exists()
    assert json_path.exists()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["total_steps"] == 50
    assert summary["rmse_ate_pos_m"] < 0.15
    assert summary["obstacle_injection_step"] == 25
    assert any(
        record.step > 25 and record.dstar_modified_cells > 0 for record in logger.records
    )
