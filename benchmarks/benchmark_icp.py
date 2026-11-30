"""Compare ICP nearest-neighbor backends at several scan densities."""

from __future__ import annotations

import time

import numpy as np

from lidar_slam import ICPConfig, ICPTracker, Pose2D


SIZES = (180, 360, 720, 1440, 3600)
WARMUP_CALLS = 20
MEASURED_CALLS = 200


def make_clouds(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, Pose2D]:
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    radii = 4.0 + 0.4 * np.sin(3.0 * angles) + rng.normal(0.0, 0.01, count)
    target = np.column_stack((radii * np.cos(angles), radii * np.sin(angles))).astype(np.float32)
    pose = Pose2D(0.08, -0.05, 0.025)
    c, s = np.cos(pose.theta), np.sin(pose.theta)
    inverse = np.array([[c, s], [-s, c]], dtype=np.float32)
    source = ((target - np.array([pose.x, pose.y], dtype=np.float32)) @ inverse.T).astype(
        np.float32
    )
    return source, target, pose


def benchmark(count: int, use_kd_tree: bool) -> tuple[float, float]:
    source, target, initial_guess = make_clouds(count, seed=count)
    tracker = ICPTracker(
        ICPConfig(
            max_iterations=2,
            max_correspondence_dist=0.5,
            min_correspondences=10,
            use_kd_tree=use_kd_tree,
        )
    )
    for _ in range(WARMUP_CALLS):
        tracker.align(source, target, initial_guess)

    started = time.perf_counter()
    for _ in range(MEASURED_CALLS):
        tracker.align(source, target, initial_guess)
    elapsed = time.perf_counter() - started
    mean_seconds = elapsed / MEASURED_CALLS
    return mean_seconds * 1000.0, 1.0 / mean_seconds


def main() -> None:
    print(
        "| Points (N) | Brute-force mean (ms) | Brute-force max Hz | "
        "KD-tree mean (ms) | KD-tree max Hz | Speedup |"
    )
    print("|---:|---:|---:|---:|---:|---:|")
    for count in SIZES:
        brute_ms, brute_hz = benchmark(count, use_kd_tree=False)
        kd_ms, kd_hz = benchmark(count, use_kd_tree=True)
        print(
            f"| {count} | {brute_ms:.3f} | {brute_hz:.1f} | "
            f"{kd_ms:.3f} | {kd_hz:.1f} | {brute_ms / kd_ms:.2f}x |"
        )


if __name__ == "__main__":
    main()
