"""Synthetic 2D LiDAR world simulator with analytical ray-AABB casting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from lidar_slam import Pose2D


@dataclass
class AABB:
    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass
class SimWorld:
    """2D continuous world with axis-aligned rectangular walls and differential-drive robot."""

    start_pose: Pose2D = field(default_factory=lambda: Pose2D(-4.5, -4.5, 0.0))
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.true_pose = Pose2D(self.start_pose.x, self.start_pose.y, self.start_pose.theta)
        self.obstacles: list[AABB] = [
            # Outer 12m x 12m arena walls (thickness 0.25m)
            AABB(-6.0, -6.0, 6.0, -5.75),
            AABB(-6.0, 5.75, 6.0, 6.0),
            AABB(-6.0, -6.0, -5.75, 6.0),
            AABB(5.75, -6.0, 6.0, 6.0),
            # Interior maze partitions
            AABB(-2.5, -5.75, -2.2, 1.5),
            AABB(1.5, -1.5, 1.8, 5.75),
            AABB(-0.5, 1.5, 1.5, 1.8),
        ]

    def add_obstacle(self, x_min: float, y_min: float, x_max: float, y_max: float) -> None:
        """Dynamically add a rectangular obstacle to the world."""
        self.obstacles.append(
            AABB(min(x_min, x_max), min(y_min, y_max), max(x_min, x_max), max(y_min, y_max))
        )

    def scan(
        self,
        robot_pose: Pose2D,
        num_beams: int = 360,
        max_range: float = 8.0,
        noise_std: float = 0.01,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fire `num_beams` rays from `robot_pose` and return `(ranges, angles)` as float32."""
        angles = np.linspace(0.0, 2.0 * math.pi, num_beams, endpoint=False, dtype=np.float64)
        world_angles = robot_pose.theta + angles
        dx = np.cos(world_angles)
        dy = np.sin(world_angles)

        inv_dx = np.where(np.abs(dx) > 1e-9, 1.0 / np.where(np.abs(dx) > 1e-9, dx, 1.0), np.inf)
        inv_dy = np.where(np.abs(dy) > 1e-9, 1.0 / np.where(np.abs(dy) > 1e-9, dy, 1.0), np.inf)

        min_ranges = np.full(num_beams, max_range, dtype=np.float64)
        ox = float(robot_pose.x)
        oy = float(robot_pose.y)

        for box in self.obstacles:
            t1 = (box.x_min - ox) * inv_dx
            t2 = (box.x_max - ox) * inv_dx
            tx_min = np.minimum(t1, t2)
            tx_max = np.maximum(t1, t2)

            t3 = (box.y_min - oy) * inv_dy
            t4 = (box.y_max - oy) * inv_dy
            ty_min = np.minimum(t3, t4)
            ty_max = np.maximum(t3, t4)

            t_enter = np.maximum(tx_min, ty_min)
            t_exit = np.minimum(tx_max, ty_max)

            hit_mask = (t_exit >= np.maximum(0.0, t_enter)) & (t_exit >= 0.0)
            t_hit = np.where(t_enter >= 0.0, t_enter, t_exit)
            min_ranges = np.where(hit_mask & (t_hit < min_ranges), t_hit, min_ranges)

        if noise_std > 0.0:
            hit = min_ranges < max_range
            noise = self._rng.normal(0.0, noise_std, size=num_beams)
            min_ranges = np.where(hit, np.clip(min_ranges + noise, 0.05, max_range - 1e-3), max_range)

        return min_ranges.astype(np.float32), angles.astype(np.float32)

    def step_robot(
        self,
        v: float,
        omega: float,
        dt: float,
        odom_noise_std: float = 0.005,
    ) -> tuple[Pose2D, Pose2D]:
        """Advance ground-truth pose and return `(true_pose, noisy_odom_delta)`."""
        mid_theta = self.true_pose.theta + 0.5 * omega * dt
        dx_world = v * math.cos(mid_theta) * dt
        dy_world = v * math.sin(mid_theta) * dt
        dtheta = omega * dt

        prev_pose = self.true_pose
        new_x = prev_pose.x + dx_world
        new_y = prev_pose.y + dy_world
        new_theta = math.atan2(math.sin(prev_pose.theta + dtheta), math.cos(prev_pose.theta + dtheta))
        self.true_pose = Pose2D(new_x, new_y, new_theta)

        # True local delta: prev_pose.inverse().compose(true_pose)
        true_delta = prev_pose.inverse().compose(self.true_pose)

        if odom_noise_std > 0.0:
            nx = float(self._rng.normal(0.0, odom_noise_std))
            ny = float(self._rng.normal(0.0, odom_noise_std))
            nt = float(self._rng.normal(0.0, odom_noise_std))
        else:
            nx = ny = nt = 0.0

        noisy_delta = Pose2D(true_delta.x + nx, true_delta.y + ny, true_delta.theta + nt)
        return self.true_pose, noisy_delta
