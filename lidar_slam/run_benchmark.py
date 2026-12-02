"""Reproducible, headless closed-loop SLAM and navigation benchmark."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

from lidar_slam import (
    DWAConfig,
    DWAPlanner,
    DStarLite,
    GridConfig,
    ICPConfig,
    ICPTracker,
    InflationConfig,
    OccupancyGrid,
    Point2D,
    Pose2D,
)
from lidar_slam.sim_world import SimWorld
from lidar_slam.telemetry import TelemetryLogger, TelemetryRecord


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _pose_error(a: Pose2D, b: Pose2D) -> tuple[float, float]:
    return math.hypot(a.x - b.x, a.y - b.y), abs(_wrap(a.theta - b.theta))


def _path_length(path, grid: OccupancyGrid) -> float:
    length = 0.0
    for a, b in zip(path, path[1:]):
        length += math.hypot(b.gx - a.gx, b.gy - a.gy) * grid.resolution
    return length


def _inject_ahead(world: SimWorld, pose: Pose2D, path, grid: OccupancyGrid) -> None:
    center_x, center_y = pose.x + 1.5 * math.cos(pose.theta), pose.y + 1.5 * math.sin(pose.theta)
    for cell in path:
        wx, wy = grid.grid_to_world(cell.gx, cell.gy)
        if math.hypot(wx - pose.x, wy - pose.y) >= 1.5:
            center_x, center_y = wx, wy
            break
    world.add_obstacle(center_x - 0.3, center_y - 0.3, center_x + 0.3, center_y + 0.3)


def run_benchmark(
    *,
    steps: int = 200,
    dt: float = 0.05,
    seed: int = 42,
    use_kd_tree: bool = True,
    robot_radius: float = 0.25,
    inflation_radius: float = 0.55,
    inject_obstacle_step: int = 60,
    out_dir: str | Path = "telemetry_logs",
) -> tuple[TelemetryLogger, Path, Path]:
    """Execute one deterministic episode and export CSV and JSON artifacts."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if inject_obstacle_step < -1:
        raise ValueError("inject_obstacle_step must be -1 or non-negative")

    start_pose = Pose2D(-4.5, -4.5, 0.0)
    goal_world = (4.5, 4.5)
    world = SimWorld(start_pose=start_pose, seed=seed)
    grid_config = GridConfig(
        width=240,
        height=240,
        resolution=0.05,
        log_odds_occ=0.85,
        log_odds_free=-0.45,
    )
    grid = OccupancyGrid(grid_config)
    icp = ICPTracker(
        ICPConfig(
            max_iterations=30,
            max_correspondence_dist=0.5,
            translation_tolerance=1e-4,
            rotation_tolerance=1e-4,
            min_correspondences=15,
            use_kd_tree=use_kd_tree,
        )
    )
    inflation = InflationConfig(
        resolution=grid_config.resolution,
        robot_radius=robot_radius,
        inflation_radius=max(robot_radius, inflation_radius),
    )
    planner = DStarLite(grid_config.width, grid_config.height, inflation)
    dwa = DWAPlanner(
        DWAConfig(
            control_dt=dt,
            weight_heading=1.5,
            weight_clearance=0.35,
            weight_velocity=1.0,
        )
    )
    start_cell = grid.world_to_grid(start_pose.x, start_pose.y)
    goal_cell = grid.world_to_grid(*goal_world)
    assert start_cell is not None and goal_cell is not None
    planner.initialize(start_cell, goal_cell)

    logger = TelemetryLogger()
    estimate = Pose2D(start_pose.x, start_pose.y, start_pose.theta)
    odom_pose = Pose2D(start_pose.x, start_pose.y, start_pose.theta)
    odom_delta = Pose2D()
    current_v = 0.0
    current_omega = 0.0
    max_range = 8.0
    num_beams = 720
    occ_threshold = 0.80

    # 3 stationary warmup scans at t = 0 to map initial surroundings cleanly.
    kf_cloud: list[Point2D] | None = None
    for _ in range(3):
        ranges, angles = world.scan(
            world.true_pose, num_beams=num_beams, max_range=max_range, noise_std=0.01
        )
        grid.update_scan(
            estimate.x,
            estimate.y,
            estimate.theta,
            ranges.tolist(),
            angles.tolist(),
            max_range,
        )
        kf_cloud = ICPTracker.polar_to_cartesian(ranges.tolist(), angles.tolist(), max_range)
    assert kf_cloud is not None
    kf_pose = Pose2D(estimate.x, estimate.y, estimate.theta)

    planner.sync_from_occupancy_grid(grid, occ_threshold=occ_threshold)
    planner.update_start(start_cell)
    planner.compute_shortest_path()
    last_path = planner.extract_path()
    if not last_path:
        raise RuntimeError(
            "Startup check failed: DStarLite.extract_path() returned empty path on tick 0."
        )

    goal_reached = False
    collision_occurred = False

    for step in range(steps):
        tick_started = time.perf_counter()
        injected_this_tick = False
        if step == inject_obstacle_step:
            _inject_ahead(world, estimate, last_path, grid)
            injected_this_tick = True

        ranges, angles = world.scan(
            world.true_pose, num_beams=num_beams, max_range=max_range, noise_std=0.01
        )
        cloud = ICPTracker.polar_to_cartesian(ranges.tolist(), angles.tolist(), max_range)
        icp_converged = False
        icp_iterations = 0
        icp_mse = 0.0
        icp_inliers = 0
        icp_latency_ms = 0.0
        if step > 0:
            guess_pose = estimate.compose(odom_delta)
            guess_from_kf = kf_pose.inverse().compose(guess_pose)
            stage_started = time.perf_counter()
            result = icp.align(cloud, kf_cloud, guess_from_kf)
            icp_latency_ms = (time.perf_counter() - stage_started) * 1000.0
            icp_converged = result.converged
            icp_iterations = result.iterations
            icp_mse = result.mean_squared_error if math.isfinite(result.mean_squared_error) else 0.0
            icp_inliers = result.inlier_count

            agrees = (
                math.hypot(result.transform.x - guess_from_kf.x, result.transform.y - guess_from_kf.y)
                < 0.15
                and abs(_wrap(result.transform.theta - guess_from_kf.theta)) < 0.15
            )
            estimate = kf_pose.compose(result.transform) if result.converged and agrees else guess_pose
            odom_pose = odom_pose.compose(odom_delta)

            rel_from_kf = kf_pose.inverse().compose(estimate)
            if math.hypot(rel_from_kf.x, rel_from_kf.y) >= 0.25 or abs(rel_from_kf.theta) >= 0.20:
                kf_cloud = cloud
                kf_pose = Pose2D(estimate.x, estimate.y, estimate.theta)

        stage_started = time.perf_counter()
        grid.update_scan(
            estimate.x,
            estimate.y,
            estimate.theta,
            ranges.tolist(),
            angles.tolist(),
            max_range,
        )
        grid_update_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        stage_started = time.perf_counter()
        modified_cells = planner.sync_from_occupancy_grid(grid, occ_threshold=occ_threshold)
        current_cell = grid.world_to_grid(estimate.x, estimate.y)
        if current_cell is not None:
            planner.update_start(current_cell)
        planner.compute_shortest_path()
        last_path = planner.extract_path()
        dstar_replan_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        carrot_x, carrot_y = goal_world
        for cell in last_path:
            wx, wy = grid.grid_to_world(cell.gx, cell.gy)
            if math.hypot(wx - estimate.x, wy - estimate.y) >= 0.80:
                carrot_x, carrot_y = wx, wy
                break
        local_goal = estimate.inverse().transform_point(Point2D(carrot_x, carrot_y))
        stage_started = time.perf_counter()
        command = dwa.compute_velocity(
            estimate, current_v, current_omega, local_goal, planner, grid
        )
        dwa_control_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        ate_pos, ate_heading = _pose_error(estimate, world.true_pose)
        odom_drift, _ = _pose_error(odom_pose, world.true_pose)
        total_tick_latency_ms = (time.perf_counter() - tick_started) * 1000.0
        logger.record(
            TelemetryRecord(
                step=step,
                sim_time_s=step * dt,
                true_x=world.true_pose.x,
                true_y=world.true_pose.y,
                true_theta=world.true_pose.theta,
                est_x=estimate.x,
                est_y=estimate.y,
                est_theta=estimate.theta,
                odom_x=odom_pose.x,
                odom_y=odom_pose.y,
                odom_theta=odom_pose.theta,
                ate_pos_m=ate_pos,
                ate_heading_rad=ate_heading,
                odom_drift_m=odom_drift,
                icp_converged=icp_converged,
                icp_iterations=icp_iterations,
                icp_mse=icp_mse,
                icp_inliers=icp_inliers,
                icp_latency_ms=icp_latency_ms,
                grid_update_latency_ms=grid_update_latency_ms,
                dstar_modified_cells=modified_cells,
                dstar_expanded_nodes=planner.last_expanded_count,
                dstar_replan_latency_ms=dstar_replan_latency_ms,
                dstar_path_length_m=_path_length(last_path, grid),
                dwa_cmd_v=command.v,
                dwa_cmd_omega=command.omega,
                dwa_control_latency_ms=dwa_control_latency_ms,
                total_tick_latency_ms=total_tick_latency_ms,
                obstacle_injected=injected_this_tick,
            )
        )

        collision_occurred = collision_occurred or world.is_in_obstacle(
            world.true_pose.x, world.true_pose.y
        )
        goal_reached = (
            math.hypot(goal_world[0] - world.true_pose.x, goal_world[1] - world.true_pose.y) < 0.25
        )
        if goal_reached:
            break
        current_v, current_omega = command.v, command.omega
        _, odom_delta = world.step_robot(
            current_v, current_omega, dt, odom_noise_std=0.005
        )

    logger.set_episode_status(goal_reached=goal_reached, collision_occurred=collision_occurred)
    output_dir = Path(out_dir)
    csv_path = logger.export_csv(output_dir / f"run_seed{seed}.csv")
    json_path = logger.export_summary_json(output_dir / f"summary_seed{seed}.json")
    return logger, csv_path, json_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Headless SLAM and navigation benchmark")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    kd_group = parser.add_mutually_exclusive_group()
    kd_group.add_argument("--use-kd-tree", dest="use_kd_tree", action="store_true")
    kd_group.add_argument("--no-kd-tree", dest="use_kd_tree", action="store_false")
    parser.set_defaults(use_kd_tree=True)
    parser.add_argument("--robot-radius", type=float, default=0.25)
    parser.add_argument("--inflation-radius", type=float, default=0.55)
    parser.add_argument("--inject-obstacle-step", type=int, default=60)
    parser.add_argument("--out-dir", type=str, default="telemetry_logs")
    args = parser.parse_args(argv)
    logger, csv_path, json_path = run_benchmark(
        steps=args.steps,
        dt=args.dt,
        seed=args.seed,
        use_kd_tree=args.use_kd_tree,
        robot_radius=args.robot_radius,
        inflation_radius=args.inflation_radius,
        inject_obstacle_step=args.inject_obstacle_step,
        out_dir=args.out_dir,
    )
    logger.print_summary_table()
    print(f"\nCSV: {csv_path}\nJSON: {json_path}")


if __name__ == "__main__":
    main()
