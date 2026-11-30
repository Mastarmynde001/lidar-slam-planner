#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "slam_core/dstar_lite.hpp"
#include "slam_core/icp_tracker.hpp"
#include "slam_core/occupancy_grid.hpp"

namespace slam_core {

struct DWAConfig {
    float max_v{1.0F};
    float min_v{0.0F};
    float max_omega{1.8F};
    float max_accel_v{1.5F};
    float max_accel_omega{3.0F};
    float control_dt{0.05F};
    float sim_horizon{1.5F};
    float sim_dt{0.1F};
    int v_samples{15};
    int omega_samples{25};
    float weight_heading{1.2F};
    float weight_clearance{1.0F};
    float weight_velocity{0.6F};
};

struct TrajectorySample {
    float x{0.0F};
    float y{0.0F};
    float theta{0.0F};
    float time{0.0F};
};

struct VelocityCmd {
    static constexpr std::size_t kMaxTrajectorySamples = 512U;
    float v{0.0F};
    float omega{0.0F};
    std::array<TrajectorySample, kMaxTrajectorySamples> trajectory{};
    std::size_t trajectory_size{0U};
};

/// Dynamic Window Approach controller with preallocated rollout buffers.
class DWAPlanner {
public:
    explicit DWAPlanner(const DWAConfig& config = DWAConfig{});

    [[nodiscard]] VelocityCmd compute_velocity(const Pose2D& pose,
                                                float curr_v,
                                                float curr_omega,
                                                const Point2D& local_goal,
                                                const DStarLite& planner,
                                                const OccupancyGrid& grid);

    [[nodiscard]] const DWAConfig& config() const noexcept { return config_; }
    [[nodiscard]] const std::vector<TrajectorySample>& best_trajectory() const noexcept {
        return best_trajectory_;
    }

private:
    [[nodiscard]] bool rollout_is_safe(const TrajectorySample& sample,
                                       float v,
                                       float omega,
                                       bool check_braking_arc,
                                       const DStarLite& planner,
                                       const OccupancyGrid& grid,
                                       float& clearance) const;
    void simulate(const Pose2D& pose, float v, float omega,
                  std::vector<TrajectorySample>& output) const;
    [[nodiscard]] float wrap_angle(float angle) const noexcept;

    DWAConfig config_;
    std::vector<TrajectorySample> candidate_trajectory_;
    std::vector<TrajectorySample> best_trajectory_;
    std::size_t rollout_samples_{0U};
};

}  // namespace slam_core
