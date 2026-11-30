#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "slam_core/point2d.hpp"

namespace slam_core {

struct alignas(16) KDNode {
    Point2D point{};
    std::int32_t left_child{-1};
    std::int32_t right_child{-1};
};
static_assert(sizeof(KDNode) == 16U);

/// Flat, reusable-storage 2D KD-tree for exact nearest-neighbor queries.
class FlatKDTree2D {
public:
    void build(const std::vector<Point2D>& points);
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }
    [[nodiscard]] Point2D nearest_neighbor(const Point2D& query) const noexcept;
    [[nodiscard]] float nearest_squared_distance(const Point2D& query) const noexcept;
    [[nodiscard]] Point2D nearest_neighbor(const Point2D& query,
                                           float& squared_distance) const noexcept;

private:
    [[nodiscard]] std::int32_t build_recursive(std::size_t begin,
                                               std::size_t end,
                                               std::uint8_t axis);
    void search_recursive(std::int32_t node_index,
                          std::uint8_t axis,
                          const Point2D& query,
                          float& best_distance,
                          Point2D& best_point) const noexcept;

    std::vector<KDNode> nodes_;
    std::vector<Point2D> scratch_points_;
    std::int32_t root_{-1};
};

}  // namespace slam_core
