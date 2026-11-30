#pragma once

#include <vector>

#include "slam_core/kd_tree.hpp"
#include "slam_core/point2d.hpp"

namespace slam_core {

/// 2D rigid body pose / SE(2) transform (x, y, theta).
struct Pose2D {
    float x{0.0F};
    float y{0.0F};
    float theta{0.0F};

    [[nodiscard]] constexpr bool operator==(const Pose2D&) const noexcept = default;

    /// Apply this rigid transform to a 2D point.
    [[nodiscard]] Point2D transform_point(const Point2D& p) const noexcept;

    /// Compose transforms: returns T_this * T_other (applies `other` first, then `this`).
    /// Wraps resulting theta into [-pi, pi].
    [[nodiscard]] Pose2D compose(const Pose2D& other) const noexcept;

    /// Return the inverse rigid transform T^{-1}.
    [[nodiscard]] Pose2D inverse() const noexcept;
};

/// Configuration parameters for 2D Point-to-Point ICP.
struct ICPConfig {
    int max_iterations{30};
    float max_correspondence_dist{0.5F};
    float translation_tolerance{1e-4F};
    float rotation_tolerance{1e-4F};
    int min_correspondences{10};
    bool use_kd_tree{true};
};

/// Result of a 2D ICP scan alignment.
struct ICPResult {
    Pose2D transform{};
    bool converged{false};
    int iterations{0};
    float mean_squared_error{0.0F};
    int inlier_count{0};
};

/// 2D Point-to-Point Iterative Closest Point (ICP) scan matcher.
class ICPTracker {
public:
    explicit ICPTracker(const ICPConfig& config = ICPConfig{});

    /// Convert polar LiDAR returns into local Cartesian Point2D coordinates.
    /// Filters out invalid returns (<= 0, >= max_range, or NaN).
    [[nodiscard]] static std::vector<Point2D> polar_to_cartesian(
        const std::vector<float>& ranges,
        const std::vector<float>& angles,
        float max_range);

    /// Align `source` points to `target` points starting from `initial_guess`.
    /// Performs zero dynamic heap allocations inside the iteration loop.
    [[nodiscard]] ICPResult align(const std::vector<Point2D>& source,
                                    const std::vector<Point2D>& target,
                                    const Pose2D& initial_guess = Pose2D{});

    [[nodiscard]] const ICPConfig& config() const noexcept { return config_; }

private:
    ICPConfig config_;
    std::vector<Point2D> transformed_source_;
    std::vector<Point2D> matched_src_;
    std::vector<Point2D> matched_dst_;
    FlatKDTree2D target_tree_;
};

}  // namespace slam_core
