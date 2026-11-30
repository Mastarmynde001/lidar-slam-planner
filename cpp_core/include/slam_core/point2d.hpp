#pragma once

namespace slam_core {

/// 2D Cartesian point in meters.
struct Point2D {
    float x{0.0F};
    float y{0.0F};

    [[nodiscard]] constexpr bool operator==(const Point2D&) const noexcept = default;
};

}  // namespace slam_core
