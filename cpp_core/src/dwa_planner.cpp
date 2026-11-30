#include "slam_core/dwa_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace slam_core {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

}  // namespace

DWAPlanner::DWAPlanner(const DWAConfig& config) : config_(config) {
    if (!std::isfinite(config_.max_v) || !std::isfinite(config_.min_v) ||
        config_.min_v < 0.0F || config_.max_v < config_.min_v ||
        !std::isfinite(config_.max_omega) || config_.max_omega <= 0.0F ||
        !std::isfinite(config_.max_accel_v) || config_.max_accel_v <= 0.0F ||
        !std::isfinite(config_.max_accel_omega) || config_.max_accel_omega <= 0.0F ||
        !std::isfinite(config_.control_dt) || config_.control_dt <= 0.0F ||
        !std::isfinite(config_.sim_horizon) || config_.sim_horizon <= 0.0F ||
        !std::isfinite(config_.sim_dt) || config_.sim_dt <= 0.0F ||
        config_.v_samples <= 0 || config_.omega_samples <= 0 ||
        !std::isfinite(config_.weight_heading) || config_.weight_heading < 0.0F ||
        !std::isfinite(config_.weight_clearance) || config_.weight_clearance < 0.0F ||
        !std::isfinite(config_.weight_velocity) || config_.weight_velocity < 0.0F) {
        throw std::invalid_argument("Invalid DWA configuration.");
    }
    rollout_samples_ = static_cast<std::size_t>(std::ceil(config_.sim_horizon / config_.sim_dt)) + 1U;
    if (rollout_samples_ > VelocityCmd::kMaxTrajectorySamples) {
        throw std::invalid_argument("DWA rollout exceeds the fixed trajectory capacity.");
    }
    candidate_trajectory_.reserve(rollout_samples_);
    best_trajectory_.reserve(rollout_samples_);
}

float DWAPlanner::wrap_angle(float angle) const noexcept {
    return std::atan2(std::sin(angle), std::cos(angle));
}

void DWAPlanner::simulate(const Pose2D& pose,
                          float v,
                          float omega,
                          std::vector<TrajectorySample>& output) const {
    output.clear();
    float x = pose.x;
    float y = pose.y;
    float theta = pose.theta;
    output.push_back(TrajectorySample{x, y, theta, 0.0F});
    for (std::size_t step = 1U; step < rollout_samples_; ++step) {
        const float dt = std::min(config_.sim_dt,
                                  config_.sim_horizon - static_cast<float>(step - 1U) * config_.sim_dt);
        if (std::abs(omega) < 1e-5F) {
            x += v * dt * std::cos(theta);
            y += v * dt * std::sin(theta);
        } else {
            const float next_theta = theta + omega * dt;
            x += (v / omega) * (std::sin(next_theta) - std::sin(theta));
            y -= (v / omega) * (std::cos(next_theta) - std::cos(theta));
            theta = next_theta;
        }
        theta = wrap_angle(theta);
        output.push_back(TrajectorySample{
            x, y, theta, std::min(config_.sim_horizon, static_cast<float>(step) * config_.sim_dt)});
    }
}

bool DWAPlanner::rollout_is_safe(const TrajectorySample& sample,
                                 float v,
                                 float omega,
                                 bool check_braking_arc,
                                 const DStarLite& planner,
                                 const OccupancyGrid& grid,
                                 float& clearance) const {
    const auto center = grid.world_to_grid(sample.x, sample.y);
    if (!center.has_value() || !planner.in_bounds(center->gx, center->gy) ||
        planner.is_blocked(center->gx, center->gy) ||
        grid.get_probability(center->gx, center->gy) >= 0.65F) {
        clearance = 0.0F;
        return false;
    }

    const float penalty = planner.cell_penalty(center->gx, center->gy);
    clearance = 1.0F / (1.0F + penalty);
    if (!check_braking_arc || v <= 0.0F) {
        return true;
    }

    // Roll out the candidate's braking arc at no more than half-cell spacing.
    // This checks the stopping distance without a per-sample square map scan.
    const float max_check_dt = std::min(
        config_.sim_dt,
        grid.resolution() / (2.0F * std::max(config_.max_v, 1e-3F)));
    const float stop_time = v / config_.max_accel_v;
    float elapsed = 0.0F;
    float x = sample.x;
    float y = sample.y;
    float theta = sample.theta;
    float speed = v;
    while (elapsed < stop_time) {
        const float step = std::min(max_check_dt, stop_time - elapsed);
        const float midpoint_speed = std::max(
            0.0F, speed - 0.5F * config_.max_accel_v * step);
        const float midpoint_theta = theta + 0.5F * omega * step;
        x += midpoint_speed * step * std::cos(midpoint_theta);
        y += midpoint_speed * step * std::sin(midpoint_theta);
        theta = wrap_angle(theta + omega * step);
        speed = std::max(0.0F, speed - config_.max_accel_v * step);
        elapsed += step;

        const auto braking_cell = grid.world_to_grid(x, y);
        if (!braking_cell.has_value() || planner.is_blocked(braking_cell->gx, braking_cell->gy) ||
            grid.get_probability(braking_cell->gx, braking_cell->gy) >= 0.65F) {
            return false;
        }
    }
    return true;
}

VelocityCmd DWAPlanner::compute_velocity(const Pose2D& pose,
                                         float curr_v,
                                         float curr_omega,
                                         const Point2D& local_goal,
                                         const DStarLite& planner,
                                         const OccupancyGrid& grid) {
    if (planner.width() != grid.width() || planner.height() != grid.height()) {
        throw std::invalid_argument("DWA planner and occupancy grid dimensions must match.");
    }
    const float v_min = std::max(config_.min_v, curr_v - config_.max_accel_v * config_.control_dt);
    const float v_max = std::min(config_.max_v, curr_v + config_.max_accel_v * config_.control_dt);
    const float omega_min = std::max(-config_.max_omega,
                                    curr_omega - config_.max_accel_omega * config_.control_dt);
    const float omega_max = std::min(config_.max_omega,
                                    curr_omega + config_.max_accel_omega * config_.control_dt);
    const Point2D goal_world = pose.transform_point(local_goal);
    const float sample_denominator_v = static_cast<float>(std::max(1, config_.v_samples - 1));
    const float sample_denominator_w = static_cast<float>(std::max(1, config_.omega_samples - 1));
    float best_score = -std::numeric_limits<float>::infinity();
    float best_v = 0.0F;
    float best_omega = 0.0F;
    bool found_safe = false;

    for (int vi = 0; vi < config_.v_samples; ++vi) {
        const float v = config_.v_samples == 1
                            ? 0.5F * (v_min + v_max)
                            : v_min + (v_max - v_min) * static_cast<float>(vi) /
                                          sample_denominator_v;
        for (int wi = 0; wi < config_.omega_samples; ++wi) {
            const float omega = config_.omega_samples == 1
                                    ? 0.5F * (omega_min + omega_max)
                                    : omega_min + (omega_max - omega_min) * static_cast<float>(wi) /
                                                      sample_denominator_w;
            simulate(pose, v, omega, candidate_trajectory_);
            bool safe = true;
            float min_clearance = std::numeric_limits<float>::infinity();
            for (const TrajectorySample& sample : candidate_trajectory_) {
                float clearance = 0.0F;
                const float stopping_time = v / config_.max_accel_v;
                const bool needs_braking_rollout =
                    sample.time + stopping_time > config_.sim_horizon + 1e-6F;
                if (!rollout_is_safe(sample, v, omega,
                                     needs_braking_rollout,
                                     planner, grid, clearance)) {
                    safe = false;
                    break;
                }
                min_clearance = std::min(min_clearance, clearance);
            }
            if (!safe) {
                continue;
            }

            const TrajectorySample& end = candidate_trajectory_.back();
            const float target_heading = std::atan2(goal_world.y - end.y, goal_world.x - end.x);
            const float heading_error = std::abs(wrap_angle(target_heading - end.theta));
            const float heading_score = 1.0F - heading_error / kPi;
            const float clearance_score = std::min(min_clearance, 1.0F);
            const float velocity_score = v / std::max(config_.max_v, 1e-6F);
            const float score = config_.weight_heading * heading_score +
                                config_.weight_clearance * clearance_score +
                                config_.weight_velocity * velocity_score;
            if (score > best_score) {
                best_score = score;
                best_v = v;
                best_omega = omega;
                best_trajectory_.assign(candidate_trajectory_.begin(), candidate_trajectory_.end());
                found_safe = true;
            }
        }
    }

    if (!found_safe) {
        // A rejected window means the nominal acceleration window cannot keep
        // the rollout safe; braking to zero is the emergency action.
        best_v = 0.0F;
        const float desired_omega = std::clamp(std::atan2(local_goal.y, local_goal.x),
                                               -config_.max_omega,
                                               config_.max_omega);
        best_omega = std::clamp(desired_omega, omega_min, omega_max);
        simulate(pose, best_v, best_omega, best_trajectory_);
    }

    VelocityCmd command;
    command.v = best_v;
    command.omega = best_omega;
    command.trajectory_size = std::min(best_trajectory_.size(), command.trajectory.size());
    for (std::size_t i = 0U; i < command.trajectory_size; ++i) {
        command.trajectory[i] = best_trajectory_[i];
    }
    return command;
}

}  // namespace slam_core
