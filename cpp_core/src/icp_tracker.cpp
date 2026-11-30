#include "slam_core/icp_tracker.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace slam_core {

namespace {

[[nodiscard]] float wrap_angle(float angle) noexcept {
    constexpr float kPi = std::numbers::pi_v<float>;
    constexpr float kTwoPi = 2.0F * kPi;
    float wrapped = std::fmod(angle + kPi, kTwoPi);
    if (wrapped < 0.0F) {
        wrapped += kTwoPi;
    }
    return wrapped - kPi;
}

}  // namespace

Point2D Pose2D::transform_point(const Point2D& p) const noexcept {
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    return Point2D{
        p.x * c - p.y * s + x,
        p.x * s + p.y * c + y,
    };
}

Pose2D Pose2D::compose(const Pose2D& other) const noexcept {
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    return Pose2D{
        x + other.x * c - other.y * s,
        y + other.x * s + other.y * c,
        wrap_angle(theta + other.theta),
    };
}

Pose2D Pose2D::inverse() const noexcept {
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    return Pose2D{
        -(x * c + y * s),
        x * s - y * c,
        wrap_angle(-theta),
    };
}

ICPTracker::ICPTracker(const ICPConfig& config) : config_(config) {
    if (config_.max_iterations <= 0) {
        throw std::invalid_argument("max_iterations must be positive.");
    }
    if (!std::isfinite(config_.max_correspondence_dist) ||
        config_.max_correspondence_dist <= 0.0F) {
        throw std::invalid_argument("max_correspondence_dist must be finite and positive.");
    }
    if (!std::isfinite(config_.translation_tolerance) || config_.translation_tolerance < 0.0F ||
        !std::isfinite(config_.rotation_tolerance) || config_.rotation_tolerance < 0.0F) {
        throw std::invalid_argument("Convergence tolerances must be finite and non-negative.");
    }
    if (config_.min_correspondences <= 0) {
        throw std::invalid_argument("min_correspondences must be positive.");
    }

    constexpr std::size_t kInitialScratchCapacity = 1024U;
    transformed_source_.reserve(kInitialScratchCapacity);
    matched_src_.reserve(kInitialScratchCapacity);
    matched_dst_.reserve(kInitialScratchCapacity);
}

std::vector<Point2D> ICPTracker::polar_to_cartesian(const std::vector<float>& ranges,
                                                    const std::vector<float>& angles,
                                                    float max_range) {
    if (ranges.size() != angles.size()) {
        throw std::invalid_argument("ranges and angles must have the same length.");
    }

    std::vector<Point2D> points;
    points.reserve(ranges.size());
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const float r = ranges[i];
        if (std::isnan(r) || r <= 0.0F || r >= max_range) {
            continue;
        }
        const float a = angles[i];
        points.push_back(Point2D{r * std::cos(a), r * std::sin(a)});
    }
    return points;
}

ICPResult ICPTracker::align(const std::vector<Point2D>& source,
                            const std::vector<Point2D>& target,
                            const Pose2D& initial_guess) {
    Pose2D current_transform = initial_guess;
    const auto min_corr = static_cast<std::size_t>(config_.min_correspondences);
    if (source.size() < min_corr || target.size() < min_corr) {
        return ICPResult{
            current_transform,
            false,
            0,
            std::numeric_limits<float>::infinity(),
            0,
        };
    }

    if (config_.use_kd_tree) {
        target_tree_.build(target);
    }

    // Ensure scratch buffers never reallocate inside the iteration loop.
    if (transformed_source_.capacity() < source.size()) {
        transformed_source_.reserve(source.size());
        matched_src_.reserve(source.size());
        matched_dst_.reserve(source.size());
    }

    const float max_dist_sq = config_.max_correspondence_dist * config_.max_correspondence_dist;
    bool converged = false;
    int iterations_run = 0;

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        iterations_run = iter + 1;
        transformed_source_.clear();
        matched_src_.clear();
        matched_dst_.clear();

        const float cos_t = std::cos(current_transform.theta);
        const float sin_t = std::sin(current_transform.theta);
        for (const Point2D& p : source) {
            transformed_source_.push_back(Point2D{
                p.x * cos_t - p.y * sin_t + current_transform.x,
                p.x * sin_t + p.y * cos_t + current_transform.y,
            });
        }

        for (const Point2D& p : transformed_source_) {
            float best_d2 = std::numeric_limits<float>::infinity();
            Point2D best_q{};
            if (config_.use_kd_tree) {
                best_q = target_tree_.nearest_neighbor(p, best_d2);
            } else {
                for (const Point2D& q : target) {
                    const float dx = q.x - p.x;
                    const float dy = q.y - p.y;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_q = q;
                    }
                }
            }
            if (best_d2 <= max_dist_sq) {
                matched_src_.push_back(p);
                matched_dst_.push_back(best_q);
            }
        }

        const std::size_t n_inliers = matched_src_.size();
        if (n_inliers < min_corr) {
            return ICPResult{
                current_transform,
                false,
                iterations_run,
                std::numeric_limits<float>::infinity(),
                static_cast<int>(n_inliers),
            };
        }

        float sum_px = 0.0F;
        float sum_py = 0.0F;
        float sum_qx = 0.0F;
        float sum_qy = 0.0F;
        for (std::size_t i = 0; i < n_inliers; ++i) {
            sum_px += matched_src_[i].x;
            sum_py += matched_src_[i].y;
            sum_qx += matched_dst_[i].x;
            sum_qy += matched_dst_[i].y;
        }
        const float inv_n = 1.0F / static_cast<float>(n_inliers);
        const float mean_px = sum_px * inv_n;
        const float mean_py = sum_py * inv_n;
        const float mean_qx = sum_qx * inv_n;
        const float mean_qy = sum_qy * inv_n;

        float s_xx_yy = 0.0F;
        float s_xy_yx = 0.0F;
        for (std::size_t i = 0; i < n_inliers; ++i) {
            const float ux = matched_src_[i].x - mean_px;
            const float uy = matched_src_[i].y - mean_py;
            const float vx = matched_dst_[i].x - mean_qx;
            const float vy = matched_dst_[i].y - mean_qy;
            s_xx_yy += ux * vx + uy * vy;
            s_xy_yx += ux * vy - uy * vx;
        }

        const float dtheta = std::atan2(s_xy_yx, s_xx_yy);
        const float cos_d = std::cos(dtheta);
        const float sin_d = std::sin(dtheta);
        const float dt_x = mean_qx - (mean_px * cos_d - mean_py * sin_d);
        const float dt_y = mean_qy - (mean_px * sin_d + mean_py * cos_d);

        current_transform = Pose2D{dt_x, dt_y, dtheta}.compose(current_transform);

        if (std::hypot(dt_x, dt_y) < config_.translation_tolerance &&
            std::abs(dtheta) < config_.rotation_tolerance) {
            converged = true;
            break;
        }
    }

    // Recompute final MSE across inlier pairs under the final transform.
    transformed_source_.clear();
    const float cos_t = std::cos(current_transform.theta);
    const float sin_t = std::sin(current_transform.theta);
    for (const Point2D& p : source) {
        transformed_source_.push_back(Point2D{
            p.x * cos_t - p.y * sin_t + current_transform.x,
            p.x * sin_t + p.y * cos_t + current_transform.y,
        });
    }

    float sum_d2 = 0.0F;
    int final_inliers = 0;
    for (const Point2D& p : transformed_source_) {
        float best_d2 = std::numeric_limits<float>::infinity();
        if (config_.use_kd_tree) {
            (void)target_tree_.nearest_neighbor(p, best_d2);
        } else {
            for (const Point2D& q : target) {
                const float dx = q.x - p.x;
                const float dy = q.y - p.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                }
            }
        }
        if (best_d2 <= max_dist_sq) {
            sum_d2 += best_d2;
            ++final_inliers;
        }
    }

    const float mse = (final_inliers > 0)
                          ? (sum_d2 / static_cast<float>(final_inliers))
                          : std::numeric_limits<float>::infinity();

    return ICPResult{
        current_transform,
        converged,
        iterations_run,
        mse,
        final_inliers,
    };
}

}  // namespace slam_core
