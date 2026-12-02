import math
import pytest

from lidar_slam import (
    DStarLite,
    GridConfig,
    GridCoord,
    InflationConfig,
    ICPConfig,
    ICPTracker,
    OccupancyGrid,
    Pose2D,
)
from lidar_slam.sim_world import SimWorld


def path_cost(path: list[GridCoord]) -> float:
    total = 0.0
    for a, b in zip(path, path[1:]):
        dx = abs(b.gx - a.gx)
        dy = abs(b.gy - a.gy)
        assert max(dx, dy) == 1
        total += math.sqrt(2.0) if (dx == 1 and dy == 1) else 1.0
    return total


def octile_distance(a: GridCoord, b: GridCoord) -> float:
    dx = abs(b.gx - a.gx)
    dy = abs(b.gy - a.gy)
    return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)


class TestDStarLite:
    def test_unobstructed_octile_optimality(self) -> None:
        planner = DStarLite(30, 30)
        start = GridCoord(2, 3)
        goal = GridCoord(25, 17)
        planner.initialize(start, goal)
        planner.compute_shortest_path()

        path = planner.extract_path()
        assert path
        assert path[0] == start
        assert path[-1] == goal
        assert path_cost(path) == pytest.approx(octile_distance(start, goal), abs=1e-4)

        # Pure cardinal path
        planner.initialize(GridCoord(0, 5), GridCoord(15, 5))
        planner.compute_shortest_path()
        c_path = planner.extract_path()
        assert len(c_path) == 16
        assert path_cost(c_path) == pytest.approx(15.0, abs=1e-4)

    def test_u_shaped_cul_de_sac_maze_routing(self) -> None:
        planner = DStarLite(30, 30)
        start = GridCoord(5, 15)
        goal = GridCoord(25, 15)
        planner.initialize(start, goal)

        # Build a U-shaped wall facing the start (closing right, top, and bottom)
        for y in range(8, 23):
            planner.set_obstacle(16, y, True)
        for x in range(10, 17):
            planner.set_obstacle(x, 8, True)
            planner.set_obstacle(x, 22, True)

        planner.compute_shortest_path()
        path = planner.extract_path()
        assert path
        assert path[0] == start
        assert path[-1] == goal
        for cell in path:
            assert not planner.is_blocked(cell.gx, cell.gy)

    def test_dynamic_mid_run_replanning_and_incremental_efficiency(self) -> None:
        width, height = 80, 80
        no_inflation = InflationConfig(robot_radius=0.0, inflation_radius=0.0)
        planner = DStarLite(width, height, no_inflation)
        start = GridCoord(5, 40)
        goal = GridCoord(75, 40)
        planner.initialize(start, goal)
        planner.compute_shortest_path()

        initial_path = planner.extract_path()
        assert initial_path

        # Advance robot partway along the path
        new_start = initial_path[10]
        planner.update_start(new_start)

        # Block a vertical wall directly ahead of new_start
        blocked_cells = [(new_start.gx + 10, y) for y in range(30, 51)]
        for bx, by in blocked_cells:
            planner.set_obstacle(bx, by, True)

        planner.compute_shortest_path()
        repaired_path = planner.extract_path()
        incremental_expanded = planner.last_expanded_count

        # Fresh from-scratch planner on the exact same map
        fresh = DStarLite(width, height, no_inflation)
        fresh.initialize(new_start, goal)
        for bx, by in blocked_cells:
            fresh.set_obstacle(bx, by, True)
        fresh.compute_shortest_path()
        fresh_path = fresh.extract_path()
        fresh_expanded = fresh.last_expanded_count

        assert repaired_path
        assert fresh_path
        assert repaired_path[0] == new_start
        assert repaired_path[-1] == goal
        assert path_cost(repaired_path) == pytest.approx(path_cost(fresh_path), abs=1e-4)
        assert incremental_expanded < fresh_expanded

    def test_completely_blocked_goal_returns_empty_path(self) -> None:
        planner = DStarLite(20, 20)
        start = GridCoord(2, 2)
        goal = GridCoord(15, 15)
        planner.initialize(start, goal)

        # Wall off the goal completely (including diagonal neighbors)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx != 0 or dy != 0:
                    planner.set_obstacle(goal.gx + dx, goal.gy + dy, True)

        planner.compute_shortest_path()
        assert planner.extract_path() == []


class TestDStarLiteConfigurationSpace:
    @staticmethod
    def planner(width: int = 100, height: int = 100) -> DStarLite:
        return DStarLite(
            width,
            height,
            InflationConfig(
                resolution=0.05,
                robot_radius=0.25,
                inflation_radius=0.55,
                cost_weight=5.0,
                decay_rate=8.0,
            ),
        )

    def test_path_keeps_robot_radius_clearance_from_obstacle_cell(self) -> None:
        planner = self.planner()
        start, goal = GridCoord(30, 50), GridCoord(70, 50)
        planner.set_obstacle(50, 50, True)
        planner.initialize(start, goal)
        planner.compute_shortest_path()
        path = planner.extract_path()
        assert path
        assert all(
            math.hypot(cell.gx - 50, cell.gy - 50) * 0.05 >= 0.25
            for cell in path
        )

    def test_soft_inflation_cost_centers_path_in_corridor(self) -> None:
        planner = self.planner()
        left_wall, right_wall = 30, 54  # 24 cells = 1.2 m between wall centerlines.
        for y in range(100):
            planner.set_obstacle(left_wall, y, True)
            planner.set_obstacle(right_wall, y, True)
        start, goal = GridCoord(42, 10), GridCoord(42, 89)
        planner.initialize(start, goal)
        planner.compute_shortest_path()
        path = planner.extract_path()
        assert path
        assert all(cell.gx == 42 for cell in path)
        assert planner.cell_penalty(40, 50) > planner.cell_penalty(42, 50)
        assert planner.cell_penalty(44, 50) == pytest.approx(planner.cell_penalty(40, 50))

    def test_soft_buffers_overlap_but_narrow_doorway_remains_traversable(self) -> None:
        planner = self.planner()
        doorway_x = set(range(44, 56))  # 12 cells, or 0.60 m.
        for x in range(100):
            if x not in doorway_x:
                planner.set_obstacle(x, 50, True)
        start, goal = GridCoord(50, 10), GridCoord(50, 90)
        planner.initialize(start, goal)
        planner.compute_shortest_path()
        path = planner.extract_path()
        assert path
        crossing = [cell for cell in path if cell.gy == 50]
        assert crossing
        assert all(cell.gx in (49, 50) for cell in crossing)

    def test_overlapping_lethal_disks_keep_reference_count_on_removal(self) -> None:
        planner = self.planner()
        planner.set_obstacle(30, 30, True)
        planner.set_obstacle(31, 30, True)
        assert planner.lethal_ref_count(35, 30) == 2
        planner.set_obstacle(30, 30, False)
        assert planner.is_blocked(35, 30)
        assert planner.lethal_ref_count(35, 30) == 1
        assert planner.lethal_ref_count(30, 30) > 0

    def test_inflated_cost_grid_uses_lethal_sentinel_and_soft_values(self) -> None:
        planner = self.planner(20, 20)
        planner.set_obstacle(10, 10, True)
        costs = planner.inflated_cost_grid()
        assert costs.shape == (20, 20)
        assert costs[10, 10] == -1.0
        assert costs[10, 18] > 0.0


class TestEndToEndSLAMNavigation:
    def test_closed_loop_sim_world_20_steps(self) -> None:
        start_pose = Pose2D(-4.5, -4.5, 0.0)
        goal_world = (4.5, 4.5)
        world = SimWorld(start_pose=start_pose, seed=42)

        cfg = GridConfig(width=240, height=240, resolution=0.05)
        grid = OccupancyGrid(cfg)
        icp = ICPTracker(
            ICPConfig(
                max_iterations=30,
                max_correspondence_dist=0.5,
                translation_tolerance=1e-4,
                rotation_tolerance=1e-4,
                min_correspondences=15,
            )
        )
        planner = DStarLite(
            cfg.width,
            cfg.height,
            InflationConfig(resolution=cfg.resolution, robot_radius=0.0, inflation_radius=0.0),
        )
        start_cell = grid.world_to_grid(start_pose.x, start_pose.y)
        goal_cell = grid.world_to_grid(goal_world[0], goal_world[1])
        assert start_cell is not None and goal_cell is not None
        planner.initialize(start_cell, goal_cell)

        estimated_pose = Pose2D(start_pose.x, start_pose.y, start_pose.theta)
        prev_cloud = None
        odom_delta = Pose2D()
        max_range = 8.0
        dt = 0.2

        for _ in range(20):
            ranges, angles = world.scan(world.true_pose, num_beams=720, max_range=max_range, noise_std=0.01)
            cloud = ICPTracker.polar_to_cartesian(ranges.tolist(), angles.tolist(), max_range)
            if prev_cloud is not None:
                # ICP maps the current scan into the previous scan frame.
                res = icp.align(cloud, prev_cloud, odom_delta)
                icp_delta = res.transform
                agrees = (
                    math.hypot(icp_delta.x - odom_delta.x, icp_delta.y - odom_delta.y) < 0.08
                    and abs(math.atan2(
                        math.sin(icp_delta.theta - odom_delta.theta),
                        math.cos(icp_delta.theta - odom_delta.theta),
                    )) < 0.15
                )
                step_tf = icp_delta if res.converged and agrees else odom_delta
                estimated_pose = estimated_pose.compose(step_tf)
            prev_cloud = cloud

            grid.update_scan(
                estimated_pose.x,
                estimated_pose.y,
                estimated_pose.theta,
                ranges.tolist(),
                angles.tolist(),
                max_range,
            )
            planner.sync_from_occupancy_grid(grid, occ_threshold=0.80)
            cur_cell = grid.world_to_grid(estimated_pose.x, estimated_pose.y)
            assert cur_cell is not None
            planner.update_start(cur_cell)
            planner.compute_shortest_path()
            path = planner.extract_path()
            assert len(path) > 0

            # Follow next waypoint
            target_wx, target_wy = goal_world
            for cell in path:
                wx, wy = grid.grid_to_world(cell.gx, cell.gy)
                if math.hypot(wx - estimated_pose.x, wy - estimated_pose.y) >= 0.35:
                    target_wx, target_wy = wx, wy
                    break
            heading = math.atan2(target_wy - estimated_pose.y, target_wx - estimated_pose.x)
            err = math.atan2(math.sin(heading - estimated_pose.theta), math.cos(heading - estimated_pose.theta))
            omega = max(-1.5, min(1.5, 2.0 * err))
            v = 0.5 * max(0.1, math.cos(err))
            _, odom_delta = world.step_robot(v, omega, dt, odom_noise_std=0.005)

        # The final wheel increment was produced after the last scan update.
        estimated_pose = estimated_pose.compose(odom_delta)
        drift = math.hypot(world.true_pose.x - estimated_pose.x, world.true_pose.y - estimated_pose.y)
        assert drift < 0.10

    def test_sim_world_spawn_clearance_and_no_ray_tunneling(self) -> None:
        import numpy as np

        world = SimWorld(start_pose=Pose2D(-4.5, -4.5, 0.0), seed=42)
        for box in world.obstacles:
            # No interior or outer obstacle may overlap [-5.5, -3.0] x [-5.5, -3.0]
            overlaps_spawn = (
                box.x_max > -5.5 and box.x_min < -3.0 and box.y_max > -5.5 and box.y_min < -3.0
            )
            assert not overlaps_spawn

        # Rays fired from (-4.5, -4.5) must stop at partition x = -2.5 without tunneling
        ranges, angles = world.scan(Pose2D(-4.5, -4.5, 0.0), num_beams=720, max_range=8.0, noise_std=0.0)
        assert np.all(np.isfinite(ranges))
        # Beam at angle 0.0 points along +x directly into partition x in [-2.5, -2.2], y in [-5.75, 1.5]
        assert ranges[0] == pytest.approx(2.0, abs=1e-4)

        # Ray exactly aligned with box edge must not produce NaN
        edge_ranges, _ = world.scan(Pose2D(-2.5, 2.5, 0.0), num_beams=720, max_range=8.0, noise_std=0.0)
        assert np.all(np.isfinite(edge_ranges))

    def test_single_hit_noise_rejected_until_consistent_hits(self) -> None:
        cfg = GridConfig(width=40, height=40, resolution=0.05)
        grid = OccupancyGrid(cfg)
        planner = DStarLite(
            cfg.width,
            cfg.height,
            InflationConfig(resolution=cfg.resolution, robot_radius=0.25, inflation_radius=0.55),
        )
        start = grid.world_to_grid(-0.5, 0.0)
        goal = grid.world_to_grid(0.5, 0.0)
        assert start is not None and goal is not None
        planner.initialize(start, goal)

        # Single noisy ray hit gives p = 0.70 < 0.80 -> must NOT trigger C-Space inflation
        grid.update_ray(-0.5, 0.0, 0.0, 0.0, True)
        hit_cell = grid.world_to_grid(0.0, 0.0)
        assert hit_cell is not None
        assert grid.get_probability(hit_cell.gx, hit_cell.gy) == pytest.approx(1.0 / (1.0 + math.exp(-0.85)), abs=1e-4)
        assert planner.sync_from_occupancy_grid(grid, occ_threshold=0.80) == 0
        assert not planner.is_blocked(hit_cell.gx, hit_cell.gy)

        # Second consistent hit gives l = 1.70 -> p = 0.845 >= 0.80 -> locks in obstacle + inflation
        grid.update_ray(-0.5, 0.0, 0.0, 0.0, True)
        assert planner.sync_from_occupancy_grid(grid, occ_threshold=0.80) == 1
        assert planner.is_blocked(hit_cell.gx, hit_cell.gy)

    def test_demo_navigates_around_maze_to_goal(self) -> None:
        from lidar_slam.demo import run_demo

        metrics = run_demo(headless_steps=900, seed=42)
        assert metrics["goal_reached"] == 1.0
        assert metrics["final_drift_m"] < 0.15
