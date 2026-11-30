import math
import numpy as np
import pytest

from lidar_slam import GridConfig, GridCoord, OccupancyGrid


class TestCoordinateRoundTripAndBoundaries:
    def test_default_config_and_prior(self) -> None:
        cfg = GridConfig(width=100, height=80, resolution=0.05)
        assert cfg.origin_x == pytest.approx(-2.5)
        assert cfg.origin_y == pytest.approx(-2.0)

        grid = OccupancyGrid(cfg)
        raw = grid.raw_log_odds()
        probs = grid.probability_grid()
        assert raw.shape == (80, 100)
        assert probs.shape == (80, 100)
        assert raw.dtype == np.float32
        assert probs.dtype == np.float32
        np.testing.assert_allclose(raw, 0.0)
        np.testing.assert_allclose(probs, 0.5)

    def test_world_to_grid_and_grid_to_world_round_trip(self) -> None:
        cfg = GridConfig(width=40, height=30, resolution=0.1)
        grid = OccupancyGrid(cfg)

        center_coord = grid.world_to_grid(0.0, 0.0)
        assert center_coord == GridCoord(20, 15)

        for gx in (0, 10, 20, 39):
            for gy in (0, 7, 15, 29):
                wx, wy = grid.grid_to_world(gx, gy)
                assert grid.world_to_grid(wx, wy) == GridCoord(gx, gy)

    def test_out_of_bounds_returns_none(self) -> None:
        cfg = GridConfig(width=10, height=10, resolution=1.0, origin_x=0.0, origin_y=0.0)
        grid = OccupancyGrid(cfg)

        assert grid.in_bounds(0, 0)
        assert grid.in_bounds(9, 9)
        assert not grid.in_bounds(-1, 0)
        assert not grid.in_bounds(10, 0)
        assert not grid.in_bounds(0, 10)

        assert grid.world_to_grid(-0.01, 5.0) is None
        assert grid.world_to_grid(10.0, 5.0) is None
        assert grid.world_to_grid(5.0, 10.0) is None
        assert grid.world_to_grid(float("nan"), 5.0) is None

        with pytest.raises(IndexError):
            grid.get_log_odds(10, 0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"width": 0},
            {"height": -5},
            {"resolution": 0.0},
            {"resolution": -0.1},
            {"log_odds_min": 2.0, "log_odds_max": -2.0},
        ],
    )
    def test_invalid_config_raises(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            OccupancyGrid(GridConfig(**kwargs))


class TestBresenham8Octants:
    @pytest.mark.parametrize(
        "start,end",
        [
            # All 8 octants (shallow & steep)
            (GridCoord(0, 0), GridCoord(9, 4)),
            (GridCoord(0, 0), GridCoord(4, 9)),
            (GridCoord(0, 0), GridCoord(-4, 9)),
            (GridCoord(0, 0), GridCoord(-9, 4)),
            (GridCoord(0, 0), GridCoord(-9, -4)),
            (GridCoord(0, 0), GridCoord(-4, -9)),
            (GridCoord(0, 0), GridCoord(4, -9)),
            (GridCoord(0, 0), GridCoord(9, -4)),
            # Horizontal & vertical
            (GridCoord(1, 2), GridCoord(8, 2)),
            (GridCoord(8, 2), GridCoord(1, 2)),
            (GridCoord(2, 1), GridCoord(2, 8)),
            (GridCoord(2, 8), GridCoord(2, 1)),
            # 45-degree diagonals
            (GridCoord(0, 0), GridCoord(6, 6)),
            (GridCoord(6, 6), GridCoord(0, 0)),
            (GridCoord(0, 6), GridCoord(6, 0)),
            (GridCoord(6, 0), GridCoord(0, 6)),
            # Zero-length ray
            (GridCoord(3, -2), GridCoord(3, -2)),
        ],
    )
    def test_8_connected_continuity_and_endpoints(
        self, start: GridCoord, end: GridCoord
    ) -> None:
        cells = OccupancyGrid.bresenham_line(start, end)
        expected_len = max(abs(end.gx - start.gx), abs(end.gy - start.gy)) + 1
        assert len(cells) == expected_len
        assert cells[0] == start
        assert cells[-1] == end
        for a, b in zip(cells, cells[1:]):
            assert abs(b.gx - a.gx) <= 1
            assert abs(b.gy - a.gy) <= 1
            assert max(abs(b.gx - a.gx), abs(b.gy - a.gy)) == 1


class TestLogOddsConvergenceAndClamping:
    def test_monotonic_convergence_and_clamping(self) -> None:
        cfg = GridConfig(
            width=20,
            height=20,
            resolution=1.0,
            origin_x=0.0,
            origin_y=0.0,
            log_odds_occ=0.85,
            log_odds_free=-0.40,
            log_odds_min=-5.0,
            log_odds_max=5.0,
        )
        grid = OccupancyGrid(cfg)

        prev_hit = 0.0
        prev_free = 0.0
        for _ in range(25):
            grid.update_ray(0.5, 0.5, 5.5, 0.5, True)
            cur_hit = grid.get_log_odds(5, 0)
            cur_free = grid.get_log_odds(2, 0)
            assert cur_hit >= prev_hit
            assert cur_hit <= cfg.log_odds_max
            assert cur_free <= prev_free
            assert cur_free >= cfg.log_odds_min
            prev_hit = cur_hit
            prev_free = cur_free

        assert grid.get_log_odds(5, 0) == pytest.approx(cfg.log_odds_max)
        assert grid.get_log_odds(2, 0) == pytest.approx(cfg.log_odds_min)

        grid.reset()
        assert grid.get_log_odds(5, 0) == pytest.approx(0.0)
        assert grid.get_probability(5, 0) == pytest.approx(0.5)


class TestMaxRangeAndClipping:
    def test_max_range_rays_clear_free_space_without_occupying_endpoint(self) -> None:
        cfg = GridConfig(width=20, height=20, resolution=1.0, origin_x=0.0, origin_y=0.0)
        grid = OccupancyGrid(cfg)

        max_range = 8.0
        ranges = [8.0, 12.0]  # both >= max_range
        angles = [0.0, math.pi / 2.0]
        grid.update_scan(0.5, 0.5, 0.0, ranges, angles, max_range)

        # Along +x up to (8, 0) should all be free (< 0.5)
        for gx in range(9):
            assert grid.get_probability(gx, 0) < 0.5
        # Along +y up to (0, 8) should all be free (< 0.5)
        for gy in range(9):
            assert grid.get_probability(0, gy) < 0.5

    def test_out_of_bounds_ray_clips_cleanly(self) -> None:
        cfg = GridConfig(width=10, height=10, resolution=1.0, origin_x=0.0, origin_y=0.0)
        grid = OccupancyGrid(cfg)

        grid.update_ray(0.5, 0.5, 25.5, 0.5, True)
        for gx in range(10):
            assert grid.get_log_odds(gx, 0) == pytest.approx(cfg.log_odds_free)

    def test_scan_validation_and_invalid_beams(self) -> None:
        grid = OccupancyGrid(GridConfig(width=10, height=10, resolution=1.0))
        with pytest.raises(ValueError):
            grid.update_scan(0.0, 0.0, 0.0, [1.0, 2.0], [0.0], 5.0)

        # Negative / zero / NaN ranges are skipped without error
        grid.update_scan(0.0, 0.0, 0.0, [0.0, -1.0, float("nan")], [0.0, 0.5, 1.0], 5.0)
        np.testing.assert_allclose(grid.raw_log_odds(), 0.0)


class TestSyntheticRoomScan:
    def test_360_degree_box_room_scan(self) -> None:
        # 14m x 14m grid at 0.2m resolution -> 70 x 70 cells, origin at (-7, -7)
        # Room walls are at x = +/- 5.0m, y = +/- 5.0m
        cfg = GridConfig(width=70, height=70, resolution=0.2)
        grid = OccupancyGrid(cfg)

        num_beams = 720
        angles = [2.0 * math.pi * i / num_beams for i in range(num_beams)]
        half_room = 5.0
        ranges = []
        for theta in angles:
            dx = abs(math.cos(theta))
            dy = abs(math.sin(theta))
            tx = half_room / dx if dx > 1e-6 else float("inf")
            ty = half_room / dy if dy > 1e-6 else float("inf")
            ranges.append(min(tx, ty))

        # Run a few scans from (0, 0) to build strong posterior confidence
        for _ in range(3):
            grid.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range=12.0)

        # Wall cells at (+5.0, 0.0), (-5.0, 0.0), (0.0, +5.0), (0.0, -5.0)
        for wx, wy in ((5.0, 0.0), (-5.0, 0.0), (0.0, 5.0), (0.0, -5.0)):
            coord = grid.world_to_grid(wx, wy)
            assert coord is not None
            assert grid.get_probability(coord.gx, coord.gy) > 0.65

        # Interior cells well inside the room
        for wx, wy in ((0.0, 0.0), (2.0, 2.0), (-3.0, 1.5), (1.0, -3.5)):
            coord = grid.world_to_grid(wx, wy)
            assert coord is not None
            assert grid.get_probability(coord.gx, coord.gy) < 0.45

        # Cells behind the walls remain untouched at p = 0.50
        for wx, wy in ((6.2, 0.0), (-6.2, 0.0), (0.0, 6.2), (0.0, -6.2)):
            coord = grid.world_to_grid(wx, wy)
            assert coord is not None
            assert grid.get_probability(coord.gx, coord.gy) == pytest.approx(0.50)
