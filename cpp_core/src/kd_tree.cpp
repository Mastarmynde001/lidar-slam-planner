#include "slam_core/kd_tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slam_core {

void FlatKDTree2D::build(const std::vector<Point2D>& points) {
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::length_error("KD-tree point count exceeds int32 node indexing.");
    }
    scratch_points_.assign(points.begin(), points.end());
    nodes_.clear();
    nodes_.reserve(scratch_points_.size());
    root_ = build_recursive(0U, scratch_points_.size(), 0U);
}

std::int32_t FlatKDTree2D::build_recursive(std::size_t begin,
                                           std::size_t end,
                                           std::uint8_t axis) {
    if (begin >= end) {
        return -1;
    }
    const std::size_t middle = begin + (end - begin) / 2U;
    const auto compare = [axis](const Point2D& lhs, const Point2D& rhs) {
        return axis == 0U ? lhs.x < rhs.x : lhs.y < rhs.y;
    };
    std::nth_element(scratch_points_.begin() + static_cast<std::ptrdiff_t>(begin),
                     scratch_points_.begin() + static_cast<std::ptrdiff_t>(middle),
                     scratch_points_.begin() + static_cast<std::ptrdiff_t>(end),
                     compare);

    const auto node_index = static_cast<std::int32_t>(nodes_.size());
    nodes_.push_back(KDNode{scratch_points_[middle], -1, -1});
    const auto next_axis = static_cast<std::uint8_t>(axis ^ 1U);
    const std::int32_t left = build_recursive(begin, middle, next_axis);
    const std::int32_t right = build_recursive(middle + 1U, end, next_axis);
    nodes_[static_cast<std::size_t>(node_index)].left_child = left;
    nodes_[static_cast<std::size_t>(node_index)].right_child = right;
    return node_index;
}

void FlatKDTree2D::search_recursive(std::int32_t node_index,
                                    std::uint8_t axis,
                                    const Point2D& query,
                                    float& best_distance,
                                    Point2D& best_point) const noexcept {
    if (node_index < 0) {
        return;
    }
    const KDNode& node = nodes_[static_cast<std::size_t>(node_index)];
    const float dx = query.x - node.point.x;
    const float dy = query.y - node.point.y;
    const float distance = dx * dx + dy * dy;
    if (distance < best_distance) {
        best_distance = distance;
        best_point = node.point;
    }

    const float split_delta = axis == 0U ? dx : dy;
    const std::int32_t near_child = split_delta < 0.0F ? node.left_child : node.right_child;
    const std::int32_t far_child = split_delta < 0.0F ? node.right_child : node.left_child;
    const auto next_axis = static_cast<std::uint8_t>(axis ^ 1U);
    search_recursive(near_child, next_axis, query, best_distance, best_point);
    if (split_delta * split_delta <= best_distance) {
        search_recursive(far_child, next_axis, query, best_distance, best_point);
    }
}

Point2D FlatKDTree2D::nearest_neighbor(const Point2D& query) const noexcept {
    float best_distance = std::numeric_limits<float>::infinity();
    return nearest_neighbor(query, best_distance);
}

Point2D FlatKDTree2D::nearest_neighbor(const Point2D& query,
                                       float& squared_distance) const noexcept {
    Point2D point{};
    squared_distance = std::numeric_limits<float>::infinity();
    if (root_ >= 0) {
        search_recursive(root_, 0U, query, squared_distance, point);
    }
    return point;
}

float FlatKDTree2D::nearest_squared_distance(const Point2D& query) const noexcept {
    float best_distance = std::numeric_limits<float>::infinity();
    Point2D unused{};
    if (root_ >= 0) {
        search_recursive(root_, 0U, query, best_distance, unused);
    }
    return best_distance;
}

}  // namespace slam_core
