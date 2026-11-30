"""Interactive live SLAM (OccupancyGrid + ICPTracker) & D* Lite navigation demo."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
import numpy as np

from lidar_slam import (
    DStarLite,
    GridConfig,
    GridCoord,
    InflationConfig,
    ICPConfig,
    ICPTracker,
    OccupancyGrid,
    Point2D,
    Pose2D,
    DWAConfig,
    DWAPlanner,
)
from lidar_slam.sim_world import SimWorld
from lidar_slam.telemetry import TelemetryLogger, TelemetryRecord


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _compute_control(
    pose: Pose2D,
    path: list[GridCoord],
    grid: OccupancyGrid,
    goal_world: tuple[float, float],
) -> tuple[float, float]:
    """Simple proportional waypoint follower."""
    dist_to_goal = math.hypot(goal_world[0] - pose.x, goal_world[1] - pose.y)
    if dist_to_goal < 0.25 or not path:
        return 0.0, 0.0

    # Pick lookahead waypoint ~0.4m ahead along the grid path
    target_wx, target_wy = goal_world
    for cell in path:
        wx, wy = grid.grid_to_world(cell.gx, cell.gy)
        if math.hypot(wx - pose.x, wy - pose.y) >= 0.35:
            target_wx, target_wy = wx, wy
            break

    heading = math.atan2(target_wy - pose.y, target_wx - pose.x)
    err_theta = _wrap_angle(heading - pose.theta)
    omega = float(np.clip(2.2 * err_theta, -1.5, 1.5))
    v = 0.6 * max(0.1, math.cos(err_theta)) if abs(err_theta) < 1.2 else 0.05
    return v, omega


def run_demo(
    headless_steps: int = 0,
    log_csv: str | Path | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Run closed-loop SLAM + D* Lite navigation (interactive if headless_steps == 0)."""
    start_pose = Pose2D(-4.5, -4.5, 0.0)
    goal_world = (4.5, 4.5)
    world = SimWorld(start_pose=start_pose, seed=seed)

    grid_cfg = GridConfig(width=240, height=240, resolution=0.05)
    grid = OccupancyGrid(grid_cfg)
    icp = ICPTracker(
        ICPConfig(
            max_iterations=30,
            max_correspondence_dist=0.5,
            translation_tolerance=1e-4,
            rotation_tolerance=1e-4,
            min_correspondences=15,
        )
    )
    inflation = InflationConfig(
        resolution=grid_cfg.resolution,
        robot_radius=0.25,
        inflation_radius=0.55,
    )
    planner = DStarLite(grid_cfg.width, grid_cfg.height, inflation)
    dwa = DWAPlanner(DWAConfig(control_dt=0.05, sim_horizon=1.5, sim_dt=0.1))

    start_cell = grid.world_to_grid(start_pose.x, start_pose.y)
    goal_cell = grid.world_to_grid(goal_world[0], goal_world[1])
    assert start_cell is not None and goal_cell is not None
    planner.initialize(start_cell, goal_cell)

    estimated_pose = Pose2D(start_pose.x, start_pose.y, start_pose.theta)
    prev_cloud = None
    odom_delta = Pose2D()
    max_range = 8.0
    dt = 0.05
    current_v = 0.0
    current_omega = 0.0
    odom_pose = Pose2D(start_pose.x, start_pose.y, start_pose.theta)

    true_traj: list[tuple[float, float]] = [(start_pose.x, start_pose.y)]
    slam_traj: list[tuple[float, float]] = [(estimated_pose.x, estimated_pose.y)]
    telemetry = TelemetryLogger() if log_csv is not None else None
    pending_obstacle_injected = [False]

    fig = ax = img_artist = cost_artist = true_line = slam_line = path_line = arc_line = None
    if headless_steps == 0:
        import matplotlib.pyplot as plt

        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 8))
        extent = [
            grid.origin_x,
            grid.origin_x + grid.width * grid.resolution,
            grid.origin_y,
            grid.origin_y + grid.height * grid.resolution,
        ]
        img_artist = ax.imshow(
            grid.probability_grid(),
            origin="lower",
            cmap="gray_r",
            vmin=0.0,
            vmax=1.0,
            extent=extent,
        )
        cost_cmap = plt.get_cmap("YlOrRd").copy()
        cost_cmap.set_under("#d7191c", alpha=0.72)
        initial_costs = planner.inflated_cost_grid()
        cost_artist = ax.imshow(
            np.ma.masked_equal(initial_costs, 0.0),
            origin="lower",
            cmap=cost_cmap,
            vmin=1e-5,
            vmax=inflation.cost_weight,
            alpha=0.42,
            extent=extent,
        )
        (true_line,) = ax.plot([], [], "g--", linewidth=1.5, label="Ground Truth")
        (slam_line,) = ax.plot([], [], "c-", linewidth=1.5, label="ICP SLAM")
        (path_line,) = ax.plot([], [], color="orange", linewidth=2.0, label="D* Lite Path")
        (arc_line,) = ax.plot([], [], color="magenta", linewidth=2.0, label="DWA Rollout")
        ax.plot(goal_world[0], goal_world[1], "r*", markersize=12, label="Goal")
        ax.set_title("LiDAR SLAM + D* Lite (Click map to add 0.6m obstacle)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.legend(loc="upper left")

        def on_click(event) -> None:
            if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
                cx, cy = float(event.xdata), float(event.ydata)
                world.add_obstacle(cx - 0.3, cy - 0.3, cx + 0.3, cy + 0.3)
                pending_obstacle_injected[0] = True

        fig.canvas.mpl_connect("button_press_event", on_click)

    steps = headless_steps if headless_steps > 0 else 400
    last_path: list[GridCoord] = []
    for step in range(steps):
        tick_started = time.perf_counter()
        ranges, angles = world.scan(world.true_pose, num_beams=360, max_range=max_range, noise_std=0.01)
        current_cloud = ICPTracker.polar_to_cartesian(ranges.tolist(), angles.tolist(), max_range)

        icp_converged = False
        icp_iterations = 0
        icp_mse = 0.0
        icp_inliers = 0
        icp_latency_ms = 0.0
        if prev_cloud is not None:
            # ICP maps current scan points into the previous scan frame. The
            # robot pose delta uses the opposite direction.
            stage_started = time.perf_counter()
            res = icp.align(current_cloud, prev_cloud, odom_delta)
            icp_latency_ms = (time.perf_counter() - stage_started) * 1000.0
            icp_converged = res.converged
            icp_iterations = res.iterations
            icp_mse = res.mean_squared_error if math.isfinite(res.mean_squared_error) else 0.0
            icp_inliers = res.inlier_count
            icp_delta = res.transform.inverse()
            # Reject scan matches that disagree sharply with wheel odometry;
            # repetitive axis-aligned walls can otherwise produce a false ICP minimum.
            agrees = (
                math.hypot(icp_delta.x - odom_delta.x, icp_delta.y - odom_delta.y) < 0.08
                and abs(_wrap_angle(icp_delta.theta - odom_delta.theta)) < 0.15
            )
            step_transform = icp_delta if res.converged and agrees else odom_delta
            estimated_pose = estimated_pose.compose(step_transform)
            odom_pose = odom_pose.compose(odom_delta)

        prev_cloud = current_cloud

        stage_started = time.perf_counter()
        grid.update_scan(
            estimated_pose.x,
            estimated_pose.y,
            estimated_pose.theta,
            ranges.tolist(),
            angles.tolist(),
            max_range,
        )
        grid_update_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        stage_started = time.perf_counter()
        modified_cells = planner.sync_from_occupancy_grid(grid, occ_threshold=0.65)
        cur_cell = grid.world_to_grid(estimated_pose.x, estimated_pose.y)
        if cur_cell is not None:
            planner.update_start(cur_cell)
        planner.compute_shortest_path()
        last_path = planner.extract_path()
        dstar_replan_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        carrot_x, carrot_y = goal_world
        for cell in last_path:
            wx, wy = grid.grid_to_world(cell.gx, cell.gy)
            if math.hypot(wx - estimated_pose.x, wy - estimated_pose.y) >= 1.0:
                carrot_x, carrot_y = wx, wy
                break
        local_goal = estimated_pose.inverse().transform_point(Point2D(carrot_x, carrot_y))
        stage_started = time.perf_counter()
        command = dwa.compute_velocity(
            estimated_pose,
            current_v,
            current_omega,
            local_goal,
            planner,
            grid,
        )
        dwa_control_latency_ms = (time.perf_counter() - stage_started) * 1000.0

        if telemetry is not None:
            path_length = sum(
                math.hypot(b.gx - a.gx, b.gy - a.gy) * grid.resolution
                for a, b in zip(last_path, last_path[1:])
            )
            telemetry.record(
                TelemetryRecord(
                    step=step,
                    sim_time_s=step * dt,
                    true_x=world.true_pose.x,
                    true_y=world.true_pose.y,
                    true_theta=world.true_pose.theta,
                    est_x=estimated_pose.x,
                    est_y=estimated_pose.y,
                    est_theta=estimated_pose.theta,
                    odom_x=odom_pose.x,
                    odom_y=odom_pose.y,
                    odom_theta=odom_pose.theta,
                    ate_pos_m=math.hypot(estimated_pose.x - world.true_pose.x,
                                        estimated_pose.y - world.true_pose.y),
                    ate_heading_rad=abs(_wrap_angle(estimated_pose.theta - world.true_pose.theta)),
                    odom_drift_m=math.hypot(odom_pose.x - world.true_pose.x,
                                           odom_pose.y - world.true_pose.y),
                    icp_converged=icp_converged,
                    icp_iterations=icp_iterations,
                    icp_mse=icp_mse,
                    icp_inliers=icp_inliers,
                    icp_latency_ms=icp_latency_ms,
                    grid_update_latency_ms=grid_update_latency_ms,
                    dstar_modified_cells=modified_cells,
                    dstar_expanded_nodes=planner.last_expanded_count,
                    dstar_replan_latency_ms=dstar_replan_latency_ms,
                    dstar_path_length_m=path_length,
                    dwa_cmd_v=command.v,
                    dwa_cmd_omega=command.omega,
                    dwa_control_latency_ms=dwa_control_latency_ms,
                    total_tick_latency_ms=(time.perf_counter() - tick_started) * 1000.0,
                    obstacle_injected=pending_obstacle_injected[0],
                )
            )
            pending_obstacle_injected[0] = False

        true_traj.append((world.true_pose.x, world.true_pose.y))
        slam_traj.append((estimated_pose.x, estimated_pose.y))

        if fig is not None and ax is not None:
            import matplotlib.pyplot as plt

            img_artist.set_data(grid.probability_grid())
            cost_artist.set_data(
                np.ma.masked_equal(planner.inflated_cost_grid(), 0.0)
            )
            tx, ty = zip(*true_traj)
            sx, sy = zip(*slam_traj)
            true_line.set_data(tx, ty)
            slam_line.set_data(sx, sy)
            if last_path:
                px, py = zip(*(grid.grid_to_world(c.gx, c.gy) for c in last_path))
                path_line.set_data(px, py)
            else:
                path_line.set_data([], [])
            arc = command.trajectory
            arc_line.set_data([sample.x for sample in arc], [sample.y for sample in arc])
            fig.canvas.draw_idle()
            plt.pause(0.01)

        if math.hypot(goal_world[0] - world.true_pose.x, goal_world[1] - world.true_pose.y) < 0.25:
            break

        current_v, current_omega = command.v, command.omega
        _, odom_delta = world.step_robot(current_v, current_omega, dt, odom_noise_std=0.005)

    # Account for the final wheel increment, which follows the last scan.
    if steps > 0 and not (
        math.hypot(goal_world[0] - world.true_pose.x, goal_world[1] - world.true_pose.y) < 0.25
    ):
        estimated_pose = estimated_pose.compose(odom_delta)

    if fig is not None:
        import matplotlib.pyplot as plt

        plt.ioff()
        plt.show()

    collision = any(
        box.x_min <= world.true_pose.x <= box.x_max
        and box.y_min <= world.true_pose.y <= box.y_max
        for box in world.obstacles
    )
    goal_reached = math.hypot(goal_world[0] - world.true_pose.x,
                              goal_world[1] - world.true_pose.y) < 0.25
    if telemetry is not None:
        telemetry.set_episode_status(goal_reached=goal_reached, collision_occurred=collision)
        telemetry.export_csv(log_csv)

    drift = math.hypot(
        world.true_pose.x - estimated_pose.x,
        world.true_pose.y - estimated_pose.y,
    )
    return {
        "final_drift_m": drift,
        "path_length": float(len(last_path)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LiDAR SLAM + D* Lite Navigation Demo")
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="Run N steps without GUI (0 runs interactive Matplotlib window).",
    )
    parser.add_argument("--log-csv", type=Path, default=None, help="Export per-tick telemetry CSV.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for simulator noise.")
    args = parser.parse_args()
    metrics = run_demo(headless_steps=args.headless_steps, log_csv=args.log_csv, seed=args.seed)
    print(
        f"Demo finished: final_drift_m={metrics['final_drift_m']:.4f}, "
        f"path_length={int(metrics['path_length'])}"
    )


if __name__ == "__main__":
    main()
