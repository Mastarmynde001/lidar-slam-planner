import math
import numpy as np
import pytest

from lidar_slam import FlatKDTree2D, ICPConfig, ICPTracker, Point2D, Pose2D


def make_l_shaped_room(n_per_wall: int = 50, length: float = 4.0) -> np.ndarray:
    """Generate an L-shaped corner room point cloud (non-uniformly sampled along walls)."""
    rng = np.random.default_rng(123)
    t_h = np.sort(rng.uniform(0.0, length, n_per_wall)).astype(np.float32)
    t_v = np.sort(rng.uniform(0.05, length, n_per_wall)).astype(np.float32)
    return np.vstack([
        np.column_stack([t_h, np.zeros_like(t_h)]),
        np.column_stack([np.zeros_like(t_v), t_v]),
    ]).astype(np.float32)


def apply_pose_np(points: np.ndarray, pose: Pose2D) -> np.ndarray:
    c = math.cos(pose.theta)
    s = math.sin(pose.theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return (points @ rot.T + np.array([pose.x, pose.y], dtype=np.float32)).astype(np.float32)


class TestPose2DAlgebra:
    def test_transform_point_and_compose_and_inverse(self) -> None:
        t = Pose2D(x=1.25, y=-0.75, theta=0.6)
        p = Point2D(2.0, -1.0)
        p_t = t.transform_point(p)

        c, s = math.cos(t.theta), math.sin(t.theta)
        assert p_t.x == pytest.approx(p.x * c - p.y * s + t.x, abs=1e-5)
        assert p_t.y == pytest.approx(p.x * s + p.y * c + t.y, abs=1e-5)

        t_inv = t.inverse()
        ident = t.compose(t_inv)
        assert ident.x == pytest.approx(0.0, abs=1e-5)
        assert ident.y == pytest.approx(0.0, abs=1e-5)
        assert ident.theta == pytest.approx(0.0, abs=1e-5)

        ident2 = t_inv.compose(t)
        assert ident2.x == pytest.approx(0.0, abs=1e-5)
        assert ident2.y == pytest.approx(0.0, abs=1e-5)
        assert ident2.theta == pytest.approx(0.0, abs=1e-5)

        # Round-trip point via inverse
        p_back = t_inv.transform_point(p_t)
        assert p_back.x == pytest.approx(p.x, abs=1e-5)
        assert p_back.y == pytest.approx(p.y, abs=1e-5)

    def test_compose_wraps_theta(self) -> None:
        a = Pose2D(0.0, 0.0, 2.5)
        b = Pose2D(0.0, 0.0, 2.5)
        c = a.compose(b)
        assert -math.pi <= c.theta <= math.pi


class TestICPAlignment:
    def test_kd_tree_matches_brute_force_randomized(self) -> None:
        rng = np.random.default_rng(2026)
        tree = FlatKDTree2D()
        for _ in range(50):
            count = int(rng.integers(50, 1001))
            targets = rng.uniform(-20.0, 20.0, size=(count, 2)).astype(np.float32)
            queries = rng.uniform(-20.0, 20.0, size=(count, 2)).astype(np.float32)
            target_points = [Point2D(float(x), float(y)) for x, y in targets]
            tree.build(target_points)
            for qx, qy in queries:
                query = Point2D(float(qx), float(qy))
                d2 = np.sum((targets - np.array([qx, qy], dtype=np.float32)) ** 2, axis=1)
                nearest_index = int(np.argmin(d2))
                point, tree_d2 = tree.nearest_neighbor(query)
                assert tree_d2 == pytest.approx(float(d2[nearest_index]), abs=1e-6)
                assert point == target_points[nearest_index]

    def test_kd_tree_and_brute_force_icp_equivalence(self) -> None:
        target = make_l_shaped_room(120, 4.0)
        expected = Pose2D(0.12, -0.08, 0.1)
        source = apply_pose_np(target, expected.inverse())
        base = dict(
            max_iterations=80,
            max_correspondence_dist=1.5,
            translation_tolerance=1e-5,
            rotation_tolerance=1e-5,
            min_correspondences=10,
        )
        kd = ICPTracker(ICPConfig(**base, use_kd_tree=True)).align(source, target)
        brute = ICPTracker(ICPConfig(**base, use_kd_tree=False)).align(source, target)
        assert kd.converged and brute.converged
        assert kd.transform.x == pytest.approx(brute.transform.x, abs=1e-5)
        assert kd.transform.y == pytest.approx(brute.transform.y, abs=1e-5)
        assert kd.transform.theta == pytest.approx(brute.transform.theta, abs=1e-5)

    def test_exact_noise_free_recovery_list_and_numpy(self) -> None:
        target_np = make_l_shaped_room(n_per_wall=120, length=4.0)
        gt = Pose2D(x=0.25, y=-0.18, theta=0.22)
        # source is shifted by inverse(gt) so that align(source, target) recovers gt
        source_np = apply_pose_np(target_np, gt.inverse())

        tracker = ICPTracker(
            ICPConfig(
                max_iterations=80,
                max_correspondence_dist=1.5,
                translation_tolerance=1e-5,
                rotation_tolerance=1e-5,
                min_correspondences=10,
            )
        )

        # NumPy (N, 2) interface
        res_np = tracker.align(source_np, target_np)
        assert res_np.converged
        assert res_np.inlier_count == len(source_np)
        assert res_np.mean_squared_error < 1e-6
        assert res_np.transform.x == pytest.approx(gt.x, abs=1e-3)
        assert res_np.transform.y == pytest.approx(gt.y, abs=1e-3)
        assert res_np.transform.theta == pytest.approx(gt.theta, abs=1e-3)

        # list[Point2D] interface
        src_list = [Point2D(float(x), float(y)) for x, y in source_np]
        tgt_list = [Point2D(float(x), float(y)) for x, y in target_np]
        res_list = tracker.align(src_list, tgt_list)
        assert res_list.converged
        assert res_list.transform.x == pytest.approx(gt.x, abs=1e-3)
        assert res_list.transform.y == pytest.approx(gt.y, abs=1e-3)
        assert res_list.transform.theta == pytest.approx(gt.theta, abs=1e-3)

    def test_noisy_scan_with_outlier_rejection(self) -> None:
        rng = np.random.default_rng(42)
        target_np = make_l_shaped_room(n_per_wall=50, length=5.0)
        gt = Pose2D(x=0.15, y=0.12, theta=-0.15)
        clean_source = apply_pose_np(target_np, gt.inverse())
        noisy_source = clean_source + rng.normal(0.0, 0.01, size=clean_source.shape).astype(
            np.float32
        )

        # Add 15 distant outliers (> 2.0 m away)
        outliers = rng.uniform(low=8.0, high=12.0, size=(15, 2)).astype(np.float32)
        source_with_outliers = np.vstack([noisy_source, outliers])

        tracker = ICPTracker(
            ICPConfig(
                max_iterations=60,
                max_correspondence_dist=0.5,
                translation_tolerance=1e-4,
                rotation_tolerance=1e-4,
                min_correspondences=10,
            )
        )
        res = tracker.align(source_with_outliers, target_np)
        assert res.converged
        assert res.inlier_count == len(noisy_source)
        assert res.transform.x == pytest.approx(gt.x, abs=0.02)
        assert res.transform.y == pytest.approx(gt.y, abs=0.02)
        assert res.transform.theta == pytest.approx(gt.theta, abs=0.02)

    def test_odometry_initial_guess_rescue(self) -> None:
        target_np = make_l_shaped_room(n_per_wall=120, length=4.5)
        gt = Pose2D(x=0.30, y=-0.20, theta=0.75)
        source_np = apply_pose_np(target_np, gt.inverse())

        tracker = ICPTracker(
            ICPConfig(
                max_iterations=80,
                max_correspondence_dist=0.8,
                translation_tolerance=1e-5,
                rotation_tolerance=1e-5,
                min_correspondences=10,
            )
        )
        guess = Pose2D(x=0.25, y=-0.15, theta=0.65)
        res = tracker.align(source_np, target_np, guess)
        assert res.converged
        assert res.transform.x == pytest.approx(gt.x, abs=1e-3)
        assert res.transform.y == pytest.approx(gt.y, abs=1e-3)
        assert res.transform.theta == pytest.approx(gt.theta, abs=1e-3)

    def test_insufficient_points_guard(self) -> None:
        tracker = ICPTracker(ICPConfig(min_correspondences=10))
        few_src = np.zeros((5, 2), dtype=np.float32)
        many_tgt = np.zeros((20, 2), dtype=np.float32)

        res = tracker.align(few_src, many_tgt)
        assert not res.converged
        assert res.iterations == 0
        assert res.inlier_count == 0
        assert math.isinf(res.mean_squared_error)

    def test_polar_to_cartesian_filtering(self) -> None:
        ranges = [1.0, 2.0, 0.0, -0.5, 10.0, float("nan")]
        angles = [0.0, math.pi / 2.0, 0.1, 0.2, 0.3, 0.4]
        pts = ICPTracker.polar_to_cartesian(ranges, angles, max_range=10.0)
        assert len(pts) == 2
        assert pts[0].x == pytest.approx(1.0, abs=1e-5)
        assert pts[0].y == pytest.approx(0.0, abs=1e-5)
        assert pts[1].x == pytest.approx(0.0, abs=1e-5)
        assert pts[1].y == pytest.approx(2.0, abs=1e-5)

        with pytest.raises(ValueError):
            ICPTracker.polar_to_cartesian([1.0], [0.0, 1.0], max_range=5.0)
