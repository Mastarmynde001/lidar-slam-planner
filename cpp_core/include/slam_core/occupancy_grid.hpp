#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace slam_core {

/// Integer grid cell coordinates (gx, gy).
struct GridCoord {
    int gx{0};
    int gy{0};

    [[nodiscard]] constexpr bool operator==(const GridCoord&) const noexcept = default;
};

/// Configuration parameters for a probabilistic 2D occupancy grid.
struct GridConfig {
    int width{100};
    int height{100};
    float resolution{0.05F};
    float origin_x{-(static_cast<float>(width) * resolution) / 2.0F};
    float origin_y{-(static_cast<float>(height) * resolution) / 2.0F};
    float log_odds_occ{0.85F};
    float log_odds_free{-0.45F};
    float log_odds_min{-5.0F};
    float log_odds_max{5.0F};
};

/// Probabilistic 2D occupancy grid using log-odds representation and
/// zero-allocation 8-octant integer Bresenham ray-tracing.
class OccupancyGrid {
public:
    explicit OccupancyGrid(const GridConfig& config);

    /// Convert world coordinates (meters) to grid indices, or std::nullopt if out of bounds.
    [[nodiscard]] std::optional<GridCoord> world_to_grid(float wx, float wy) const;

    /// Convert grid cell indices (gx, gy) to the world coordinates of the cell center (meters).
    [[nodiscard]] std::pair<float, float> grid_to_world(int gx, int gy) const;

    /// Check whether (gx, gy) lies within [0, width) x [0, height).
    [[nodiscard]] bool in_bounds(int gx, int gy) const noexcept;

    /// 8-octant integer Bresenham line rasterization from `start` through `end` inclusive.
    /// Uses pure integer arithmetic and reuses `out_cells` capacity.
    static void bresenham_line(GridCoord start, GridCoord end, std::vector<GridCoord>& out_cells);

    /// Trace a ray from (sensor_x, sensor_y) to (hit_x, hit_y), clipping to grid bounds.
    /// Marks intermediate cells as free; marks endpoint occupied if `is_hit` and in-bounds,
    /// or free if `is_hit == false` and in-bounds. Performs zero heap allocations.
    void update_ray(float sensor_x, float sensor_y, float hit_x, float hit_y, bool is_hit);

    /// Integrate a 2D polar LiDAR scan from pose (robot_x, robot_y, robot_theta).
    /// Throws std::invalid_argument if `ranges.size() != angles.size()`.
    void update_scan(float robot_x,
                     float robot_y,
                     float robot_theta,
                     const std::vector<float>& ranges,
                     const std::vector<float>& angles,
                     float max_range);

    /// Read log-odds at cell (gx, gy). Throws std::out_of_range if out of bounds.
    [[nodiscard]] float get_log_odds(int gx, int gy) const;

    /// Read occupancy probability at cell (gx, gy): 1 - 1 / (1 + exp(l)).
    [[nodiscard]] float get_probability(int gx, int gy) const;

    /// Direct read-only access to the contiguous row-major log-odds buffer.
    [[nodiscard]] const std::vector<float>& raw_log_odds() const noexcept;

    /// Compute a row-major probability grid of size width * height.
    [[nodiscard]] std::vector<float> probability_grid() const;

    /// Reset all cells to prior log-odds (0.0f, i.e., p = 0.5).
    void reset() noexcept;

    [[nodiscard]] const GridConfig& config() const noexcept { return config_; }
    [[nodiscard]] int width() const noexcept { return config_.width; }
    [[nodiscard]] int height() const noexcept { return config_.height; }
    [[nodiscard]] float resolution() const noexcept { return config_.resolution; }
    [[nodiscard]] float origin_x() const noexcept { return config_.origin_x; }
    [[nodiscard]] float origin_y() const noexcept { return config_.origin_y; }

private:
    [[nodiscard]] std::size_t linear_index(int gx, int gy) const noexcept;
    [[nodiscard]] static float log_odds_to_probability(float l) noexcept;
    void add_log_odds(int gx, int gy, float delta) noexcept;

    GridConfig config_;
    std::vector<float> log_odds_;
    std::vector<GridCoord> ray_scratch_;
};

}  // namespace slam_core
