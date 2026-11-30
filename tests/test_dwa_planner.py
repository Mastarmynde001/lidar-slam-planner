import pytest

from lidar_slam import (
    DWAConfig,
    DWAPlanner,
    DStarLite,
    GridConfig,
    GridCoord,
    InflationConfig,
    OccupancyGrid,
    Point2D,
    Pose2D,
)


def make_world() -> tuple[OccupancyGrid, DStarLite, Pose2D]:
    grid = OccupancyGrid(GridConfig(width=100, height=100, resolution=0.1))
    inflation = InflationConfig(
        resolution=0.1,
        robot_radius=0.0,
        inflation_radius=0.0,
    )
    planner = DStarLite(100, 100, inflation)
    start = grid.world_to_grid(0.0, 0.0)
    goal = grid.world_to_grid(4.0, 0.0)
    assert start is not None and goal is not None
    planner.initialize(start, goal)
    planner.compute_shortest_path()
    return grid, planner, Pose2D(0.0, 0.0, 0.0)


def test_commands_respect_dynamic_acceleration_windows() -> None:
    grid, planner, pose = make_world()
    config = DWAConfig(control_dt=0.1, max_accel_v=1.5, max_accel_omega=3.0)
    controller = DWAPlanner(config)
    curr_v, curr_omega = 0.2, 0.1

    command = controller.compute_velocity(
        pose, curr_v, curr_omega, Point2D(1.0, 0.0), planner, grid
    )

    assert abs(command.v - curr_v) <= config.max_accel_v * config.control_dt + 1e-6
    assert abs(command.omega - curr_omega) <= config.max_accel_omega * config.control_dt + 1e-6
    assert config.min_v <= command.v <= config.max_v
    assert len(command.trajectory) > 1


def test_braking_distance_rejects_rollout_before_wall() -> None:
    grid, planner, pose = make_world()
    wall_x = 58  # 0.8 m ahead of the robot's (0, 0) pose.
    for gy in range(100):
        planner.set_obstacle(wall_x, gy, True)

    config = DWAConfig(
        max_v=1.0,
        min_v=0.0,
        max_accel_v=1.0,
        control_dt=0.1,
        sim_horizon=0.5,
        sim_dt=0.1,
        v_samples=5,
        omega_samples=5,
    )
    controller = DWAPlanner(config)
    command = controller.compute_velocity(
        pose, 1.0, 0.0, Point2D(1.0, 0.0), planner, grid
    )

    # The wall is beyond the simulated arc endpoint, but inside its braking
    # distance. No sampled forward velocity can stop safely before it.
    assert command.v == pytest.approx(0.0)


def test_smooth_arc_tracks_local_goal_to_the_left() -> None:
    grid, planner, pose = make_world()
    controller = DWAPlanner(
        DWAConfig(
            control_dt=0.1,
            sim_horizon=1.0,
            sim_dt=0.1,
            v_samples=7,
            omega_samples=11,
            weight_heading=2.0,
        )
    )

    command = controller.compute_velocity(
        pose, 0.4, 0.0, Point2D(1.0, 1.0), planner, grid
    )

    assert command.v > 0.0
    assert command.omega > 0.0
    assert command.trajectory[-1].y > command.trajectory[0].y
    assert command.trajectory[-1].theta > command.trajectory[0].theta
