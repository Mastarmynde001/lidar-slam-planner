#pragma once

#include <cstddef>
#include <cstdint>
#include <queue>
#include <limits>
#include <vector>

#include "slam_core/occupancy_grid.hpp"

namespace slam_core {

struct InflationConfig {
    float resolution{0.05F};
    float robot_radius{0.25F};
    float inflation_radius{0.55F};
    float cost_weight{5.0F};
    float decay_rate{8.0F};
};

/// Lexicographic priority key for D* Lite with epsilon tie-breaking on k1.
struct DStarKey {
    float k1{0.0F};
    float k2{0.0F};

    static constexpr float kEpsilon = 1e-5F;

    [[nodiscard]] constexpr bool operator<(const DStarKey& other) const noexcept {
        if (k1 < other.k1 - kEpsilon) {
            return true;
        }
        if (other.k1 < k1 - kEpsilon) {
            return false;
        }
        return k2 < other.k2;
    }

    [[nodiscard]] constexpr bool operator>(const DStarKey& other) const noexcept {
        return other < *this;
    }

    [[nodiscard]] constexpr bool operator<=(const DStarKey& other) const noexcept {
        return !(other < *this);
    }

    [[nodiscard]] constexpr bool operator==(const DStarKey& other) const noexcept {
        return !(*this < other) && !(other < *this);
    }
};

/// 8-connected incremental heuristic path planner (Koenig & Likhachev 2002).
class DStarLite {
public:
    DStarLite(int width, int height, const InflationConfig& inflation = InflationConfig{});

    /// Reset planner state and initialize search from `start` to `goal`.
    void initialize(GridCoord start, GridCoord goal);

    /// Update obstacle state at (gx, gy) and propagate vertex updates to affected neighbors.
    void set_obstacle(int gx, int gy, bool is_blocked);

    /// Synchronize obstacle map from an OccupancyGrid; returns number of modified cells.
    std::size_t sync_from_occupancy_grid(const OccupancyGrid& grid,
                                         float occ_threshold = 0.80F);

    /// Move the robot's start cell and accumulate the heuristic key modifier k_m_.
    void update_start(GridCoord new_start);

    /// Run D* Lite Figure 4 loop until the path from `start_` is optimal or unreachable.
    void compute_shortest_path();

    /// Extract optimal 8-connected path from `start_` to `goal_`.
    /// Returns empty vector if no valid path exists.
    [[nodiscard]] std::vector<GridCoord> extract_path() const;

    [[nodiscard]] bool in_bounds(int gx, int gy) const noexcept;
    [[nodiscard]] bool is_blocked(int gx, int gy) const noexcept;
    [[nodiscard]] std::uint16_t lethal_ref_count(int gx, int gy) const noexcept;
    [[nodiscard]] float cell_penalty(int gx, int gy) const noexcept;
    [[nodiscard]] std::vector<float> cell_penalty_grid() const { return cell_penalty_; }
    [[nodiscard]] std::vector<float> inflated_cost_grid() const;
    [[nodiscard]] const InflationConfig& inflation_config() const noexcept { return inflation_; }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] GridCoord start() const noexcept { return start_; }
    [[nodiscard]] GridCoord goal() const noexcept { return goal_; }
    [[nodiscard]] int last_expanded_count() const noexcept { return last_expanded_count_; }

private:
    struct KernelOffset {
        int dx;
        int dy;
        float dist_m;
        bool is_lethal;
        float penalty;
        std::size_t penalty_level;
    };

    struct CellSnapshot {
        std::size_t index;
        bool blocked;
        float penalty;
    };

    struct QueueEntry {
        DStarKey key;
        GridCoord coord;
        std::uint32_t version{0};

        [[nodiscard]] constexpr bool operator>(const QueueEntry& other) const noexcept {
            return key > other.key;
        }
    };

    [[nodiscard]] constexpr std::size_t linear_index(int gx, int gy) const noexcept {
        return static_cast<std::size_t>(gy) * static_cast<std::size_t>(width_) +
               static_cast<std::size_t>(gx);
    }

    [[nodiscard]] static float octile_heuristic(GridCoord a, GridCoord b) noexcept;
    [[nodiscard]] float base_step_cost(GridCoord from, GridCoord to) const noexcept;
    [[nodiscard]] float edge_cost(GridCoord from, GridCoord to) const noexcept;
    [[nodiscard]] DStarKey calculate_key(GridCoord u) const noexcept;
    void update_vertex(GridCoord u);
    void discard_stale_top();

    int width_{0};
    int height_{0};
    InflationConfig inflation_{};
    GridCoord start_{};
    GridCoord last_start_{};
    GridCoord goal_{};
    float k_m_{0.0F};
    int last_expanded_count_{0};

    std::vector<float> g_;
    std::vector<float> rhs_;
    std::vector<uint8_t> raw_blocked_;
    std::vector<std::uint16_t> lethal_ref_count_;
    std::vector<float> cell_penalty_;
    std::vector<float> penalty_levels_;
    std::vector<std::uint32_t> penalty_ref_count_;
    std::vector<std::uint64_t> penalty_level_mask_;
    std::vector<KernelOffset> kernel_;
    std::vector<CellSnapshot> changed_cells_scratch_;
    std::vector<std::uint32_t> cell_version_;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> open_;
};

}  // namespace slam_core
