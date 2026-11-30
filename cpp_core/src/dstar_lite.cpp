#include "slam_core/dstar_lite.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace slam_core {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kSqrt2 = std::numbers::sqrt2_v<float>;

constexpr std::array<GridCoord, 8> kNeighbors = {{
    {1, 0},
    {-1, 0},
    {0, 1},
    {0, -1},
    {1, 1},
    {1, -1},
    {-1, 1},
    {-1, -1},
}};

}  // namespace

DStarLite::DStarLite(int width, int height, const InflationConfig& inflation)
    : width_(width), height_(height), inflation_(inflation) {
    if (width_ <= 0 || height_ <= 0) {
        throw std::invalid_argument("DStarLite grid width and height must be positive.");
    }
    if (!std::isfinite(inflation_.resolution) || inflation_.resolution <= 0.0F ||
        !std::isfinite(inflation_.robot_radius) || inflation_.robot_radius < 0.0F ||
        !std::isfinite(inflation_.inflation_radius) ||
        inflation_.inflation_radius < inflation_.robot_radius ||
        !std::isfinite(inflation_.cost_weight) || inflation_.cost_weight < 0.0F ||
        !std::isfinite(inflation_.decay_rate) || inflation_.decay_rate < 0.0F) {
        throw std::invalid_argument("Invalid DStarLite inflation configuration.");
    }
    const std::size_t total =
        static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    g_.assign(total, kInf);
    rhs_.assign(total, kInf);
    raw_blocked_.assign(total, 0U);
    lethal_ref_count_.assign(total, 0U);
    cell_penalty_.assign(total, 0.0F);
    cell_version_.assign(total, 0U);

    const int max_offset = static_cast<int>(
        std::ceil(inflation_.inflation_radius / inflation_.resolution));
    const float robot_radius_sq = inflation_.robot_radius * inflation_.robot_radius;
    const float inflation_radius_sq = inflation_.inflation_radius * inflation_.inflation_radius;
    for (int dy = -max_offset; dy <= max_offset; ++dy) {
        for (int dx = -max_offset; dx <= max_offset; ++dx) {
            const float dist_m = std::hypot(static_cast<float>(dx), static_cast<float>(dy)) *
                                 inflation_.resolution;
            const float dist_sq = dist_m * dist_m;
            if (dist_sq > inflation_radius_sq + 1e-7F) {
                continue;
            }
            const bool center = dx == 0 && dy == 0;
            const bool lethal = center ||
                                (inflation_.robot_radius > 0.0F &&
                                 dist_sq <= robot_radius_sq + 1e-7F);
            const float penalty =
                (!lethal && dist_m > inflation_.robot_radius)
                    ? inflation_.cost_weight *
                          std::exp(-inflation_.decay_rate * (dist_m - inflation_.robot_radius))
                    : 0.0F;
            kernel_.push_back(KernelOffset{
                dx, dy, dist_m, lethal, penalty, std::numeric_limits<std::size_t>::max()});
        }
    }
    for (const KernelOffset& offset : kernel_) {
        if (offset.penalty > 0.0F) {
            penalty_levels_.push_back(offset.penalty);
        }
    }
    std::sort(penalty_levels_.begin(), penalty_levels_.end());
    penalty_levels_.erase(std::unique(penalty_levels_.begin(), penalty_levels_.end()),
                          penalty_levels_.end());
    for (KernelOffset& offset : kernel_) {
        if (offset.penalty > 0.0F) {
            offset.penalty_level = static_cast<std::size_t>(
                std::lower_bound(penalty_levels_.begin(), penalty_levels_.end(), offset.penalty) -
                penalty_levels_.begin());
        }
    }
    if (!penalty_levels_.empty() &&
        total > std::numeric_limits<std::size_t>::max() / penalty_levels_.size()) {
        throw std::length_error("Soft-inflation reference table is too large.");
    }
    penalty_ref_count_.assign(total * penalty_levels_.size(), 0U);
    penalty_level_mask_.assign(total, 0U);
    changed_cells_scratch_.reserve(kernel_.size());
}

bool DStarLite::in_bounds(int gx, int gy) const noexcept {
    return gx >= 0 && gx < width_ && gy >= 0 && gy < height_;
}

bool DStarLite::is_blocked(int gx, int gy) const noexcept {
    if (!in_bounds(gx, gy)) {
        return true;
    }
    return lethal_ref_count_[linear_index(gx, gy)] > 0U;
}

std::uint16_t DStarLite::lethal_ref_count(int gx, int gy) const noexcept {
    if (!in_bounds(gx, gy)) {
        return 0U;
    }
    return lethal_ref_count_[linear_index(gx, gy)];
}

float DStarLite::cell_penalty(int gx, int gy) const noexcept {
    if (!in_bounds(gx, gy)) {
        return 0.0F;
    }
    return cell_penalty_[linear_index(gx, gy)];
}

std::vector<float> DStarLite::inflated_cost_grid() const {
    std::vector<float> result(cell_penalty_.size(), 0.0F);
    for (std::size_t idx = 0; idx < result.size(); ++idx) {
        result[idx] = lethal_ref_count_[idx] > 0U
                          ? -1.0F
                          : cell_penalty_[idx];
    }
    return result;
}

float DStarLite::octile_heuristic(GridCoord a, GridCoord b) noexcept {
    const int dx = (a.gx >= b.gx) ? (a.gx - b.gx) : (b.gx - a.gx);
    const int dy = (a.gy >= b.gy) ? (a.gy - b.gy) : (b.gy - a.gy);
    const int mn = std::min(dx, dy);
    const int mx = std::max(dx, dy);
    return static_cast<float>(mx) + (kSqrt2 - 1.0F) * static_cast<float>(mn);
}

float DStarLite::base_step_cost(GridCoord from, GridCoord to) const noexcept {
    if (!in_bounds(from.gx, from.gy) || !in_bounds(to.gx, to.gy)) {
        return kInf;
    }
    const int dx = (to.gx >= from.gx) ? (to.gx - from.gx) : (from.gx - to.gx);
    const int dy = (to.gy >= from.gy) ? (to.gy - from.gy) : (from.gy - to.gy);
    if (dx == 0 && dy == 0) {
        return 0.0F;
    }
    if (dx > 1 || dy > 1) {
        return kInf;
    }
    if (dx + dy == 1) {
        return 1.0F;
    }
    // Prevent diagonal corner-cutting: at least one adjacent cardinal cell must be free.
    if (is_blocked(to.gx, from.gy) && is_blocked(from.gx, to.gy)) {
        return kInf;
    }
    return kSqrt2;
}

float DStarLite::edge_cost(GridCoord from, GridCoord to) const noexcept {
    const float base_cost = base_step_cost(from, to);
    if (std::isinf(base_cost) || is_blocked(from.gx, from.gy) ||
        is_blocked(to.gx, to.gy)) {
        return kInf;
    }
    return base_cost + cell_penalty_[linear_index(to.gx, to.gy)];
}

DStarKey DStarLite::calculate_key(GridCoord u) const noexcept {
    const std::size_t idx = linear_index(u.gx, u.gy);
    const float g_rhs_min = std::min(g_[idx], rhs_[idx]);
    return DStarKey{
        g_rhs_min + octile_heuristic(start_, u) + k_m_,
        g_rhs_min,
    };
}

void DStarLite::initialize(GridCoord start, GridCoord goal) {
    if (!in_bounds(start.gx, start.gy) || !in_bounds(goal.gx, goal.gy)) {
        throw std::out_of_range("Start or goal coordinate is out of bounds.");
    }

    start_ = start;
    last_start_ = start;
    goal_ = goal;
    k_m_ = 0.0F;
    last_expanded_count_ = 0;

    std::fill(g_.begin(), g_.end(), kInf);
    std::fill(rhs_.begin(), rhs_.end(), kInf);
    for (std::uint32_t& v : cell_version_) {
        ++v;
    }
    decltype(open_) empty_queue;
    open_.swap(empty_queue);

    const std::size_t goal_idx = linear_index(goal_.gx, goal_.gy);
    rhs_[goal_idx] = 0.0F;
    const std::uint32_t ver = ++cell_version_[goal_idx];
    open_.push(QueueEntry{calculate_key(goal_), goal_, ver});
}

void DStarLite::update_vertex(GridCoord u) {
    if (!in_bounds(u.gx, u.gy)) {
        return;
    }
    const std::size_t idx = linear_index(u.gx, u.gy);
    if (!(u == goal_)) {
        if (is_blocked(u.gx, u.gy)) {
            rhs_[idx] = kInf;
        } else {
            float min_rhs = kInf;
            for (const GridCoord& offset : kNeighbors) {
                const GridCoord succ{u.gx + offset.gx, u.gy + offset.gy};
                const float cost = edge_cost(u, succ);
                if (!std::isinf(cost)) {
                    const float succ_g = g_[linear_index(succ.gx, succ.gy)];
                    if (!std::isinf(succ_g)) {
                        min_rhs = std::min(min_rhs, cost + succ_g);
                    }
                }
            }
            rhs_[idx] = min_rhs;
        }
    }

    const std::uint32_t ver = ++cell_version_[idx];
    const bool values_equal =
        (std::isinf(g_[idx]) && std::isinf(rhs_[idx])) || (g_[idx] == rhs_[idx]);
    if (!values_equal) {
        open_.push(QueueEntry{calculate_key(u), u, ver});
    }
}

void DStarLite::set_obstacle(int gx, int gy, bool is_blocked) {
    if (!in_bounds(gx, gy)) {
        return;
    }
    const std::size_t idx = linear_index(gx, gy);
    const std::uint8_t new_val = is_blocked ? 1U : 0U;
    if (raw_blocked_[idx] == new_val) {
        return;
    }

    for (const KernelOffset& offset : kernel_) {
            const int tx = gx + offset.dx;
            const int ty = gy + offset.dy;
            if (!in_bounds(tx, ty)) {
                continue;
            }
            const std::size_t target_idx = linear_index(tx, ty);
            if (is_blocked && offset.is_lethal &&
                lethal_ref_count_[target_idx] == std::numeric_limits<std::uint16_t>::max()) {
                throw std::overflow_error("Lethal inflation reference count overflow.");
            }
            if (is_blocked && offset.penalty_level !=
                                  std::numeric_limits<std::size_t>::max()) {
                const std::size_t hist_idx =
                    target_idx * penalty_levels_.size() + offset.penalty_level;
                if (penalty_ref_count_[hist_idx] == std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("Soft inflation reference count overflow.");
                }
            }
    }

    changed_cells_scratch_.clear();
    for (const KernelOffset& offset : kernel_) {
        const int tx = gx + offset.dx;
        const int ty = gy + offset.dy;
        if (!in_bounds(tx, ty)) {
            continue;
        }
        const std::size_t target_idx = linear_index(tx, ty);
        changed_cells_scratch_.push_back(CellSnapshot{
            target_idx,
            lethal_ref_count_[target_idx] > 0U,
            cell_penalty_[target_idx],
        });
        if (offset.is_lethal) {
            if (is_blocked) {
                ++lethal_ref_count_[target_idx];
            } else {
                if (lethal_ref_count_[target_idx] == 0U) {
                    throw std::logic_error("Lethal inflation reference count underflow.");
                }
                --lethal_ref_count_[target_idx];
            }
        }
        if (offset.penalty_level != std::numeric_limits<std::size_t>::max()) {
            const std::size_t hist_idx =
                target_idx * penalty_levels_.size() + offset.penalty_level;
            std::uint32_t& count = penalty_ref_count_[hist_idx];
            if (is_blocked) {
                if (count++ == 0U && penalty_levels_.size() <= 64U) {
                    penalty_level_mask_[target_idx] |=
                        (std::uint64_t{1} << offset.penalty_level);
                }
                cell_penalty_[target_idx] = std::max(cell_penalty_[target_idx], offset.penalty);
            } else {
                if (count == 0U) {
                    throw std::logic_error("Soft inflation reference count underflow.");
                }
                --count;
                if (count == 0U && penalty_levels_.size() <= 64U) {
                    penalty_level_mask_[target_idx] &=
                        ~(std::uint64_t{1} << offset.penalty_level);
                }
                if (cell_penalty_[target_idx] == offset.penalty) {
                    if (penalty_levels_.size() <= 64U) {
                        const std::uint64_t mask = penalty_level_mask_[target_idx];
                        cell_penalty_[target_idx] = mask == 0U
                                                        ? 0.0F
                                                        : penalty_levels_[std::bit_width(mask) - 1U];
                    } else {
                        float maximum = 0.0F;
                        for (std::size_t level = penalty_levels_.size(); level > 0U; --level) {
                            if (penalty_ref_count_[target_idx * penalty_levels_.size() + level - 1U] >
                                0U) {
                                maximum = penalty_levels_[level - 1U];
                                break;
                            }
                        }
                        cell_penalty_[target_idx] = maximum;
                    }
                }
            }
        }
    }
    raw_blocked_[idx] = new_val;

    for (const CellSnapshot& cell : changed_cells_scratch_) {
        const bool now_blocked = lethal_ref_count_[cell.index] > 0U;
        const bool effective_cost_changed =
            cell.blocked != now_blocked ||
            (!now_blocked && cell.penalty != cell_penalty_[cell.index]);
        if (!effective_cost_changed) {
            continue;
        }
        const int tx = static_cast<int>(cell.index % static_cast<std::size_t>(width_));
        const int ty = static_cast<int>(cell.index / static_cast<std::size_t>(width_));
        update_vertex(GridCoord{tx, ty});
        for (const GridCoord& offset : kNeighbors) {
            const GridCoord predecessor{tx + offset.gx, ty + offset.gy};
            if (in_bounds(predecessor.gx, predecessor.gy)) {
                update_vertex(predecessor);
            }
        }
    }
}

std::size_t DStarLite::sync_from_occupancy_grid(const OccupancyGrid& grid, float occ_threshold) {
    if (grid.width() != width_ || grid.height() != height_) {
        throw std::invalid_argument("OccupancyGrid dimensions do not match DStarLite grid.");
    }
    if (std::abs(grid.resolution() - inflation_.resolution) > 1e-6F) {
        throw std::invalid_argument("OccupancyGrid resolution does not match inflation config.");
    }
    std::size_t modified = 0U;
    for (int gy = 0; gy < height_; ++gy) {
        for (int gx = 0; gx < width_; ++gx) {
            const bool occ = (grid.get_probability(gx, gy) >= occ_threshold);
            const std::uint8_t want = occ ? 1U : 0U;
            if (raw_blocked_[linear_index(gx, gy)] != want) {
                set_obstacle(gx, gy, occ);
                ++modified;
            }
        }
    }
    return modified;
}

void DStarLite::update_start(GridCoord new_start) {
    if (!in_bounds(new_start.gx, new_start.gy)) {
        throw std::out_of_range("New start coordinate is out of bounds.");
    }
    k_m_ += octile_heuristic(last_start_, new_start);
    start_ = new_start;
    last_start_ = new_start;
}

void DStarLite::discard_stale_top() {
    while (!open_.empty()) {
        const QueueEntry& top = open_.top();
        if (top.version == cell_version_[linear_index(top.coord.gx, top.coord.gy)]) {
            break;
        }
        open_.pop();
    }
}

void DStarLite::compute_shortest_path() {
    last_expanded_count_ = 0;
    const std::size_t start_idx = linear_index(start_.gx, start_.gy);
    const int max_iters = width_ * height_ * 10;

    for (int iter = 0; iter < max_iters; ++iter) {
        discard_stale_top();
        if (open_.empty()) {
            break;
        }

        const DStarKey start_key = calculate_key(start_);
        const bool start_consistent =
            (std::isinf(g_[start_idx]) && std::isinf(rhs_[start_idx])) ||
            (g_[start_idx] == rhs_[start_idx]);
        if (!(open_.top().key < start_key) && start_consistent) {
            break;
        }

        const QueueEntry top = open_.top();
        open_.pop();
        ++last_expanded_count_;

        const GridCoord u = top.coord;
        const std::size_t u_idx = linear_index(u.gx, u.gy);
        const DStarKey k_old = top.key;
        const DStarKey k_new = calculate_key(u);

        if (k_old < k_new) {
            open_.push(QueueEntry{k_new, u, cell_version_[u_idx]});
        } else if (g_[u_idx] > rhs_[u_idx]) {
            g_[u_idx] = rhs_[u_idx];
            for (const GridCoord& offset : kNeighbors) {
                const GridCoord s{u.gx + offset.gx, u.gy + offset.gy};
                if (in_bounds(s.gx, s.gy)) {
                    update_vertex(s);
                }
            }
        } else {
            g_[u_idx] = kInf;
            update_vertex(u);
            for (const GridCoord& offset : kNeighbors) {
                const GridCoord s{u.gx + offset.gx, u.gy + offset.gy};
                if (in_bounds(s.gx, s.gy)) {
                    update_vertex(s);
                }
            }
        }
    }
}

std::vector<GridCoord> DStarLite::extract_path() const {
    const std::size_t start_idx = linear_index(start_.gx, start_.gy);
    if (std::isinf(g_[start_idx]) || is_blocked(start_.gx, start_.gy) ||
        is_blocked(goal_.gx, goal_.gy)) {
        return {};
    }

    std::vector<GridCoord> path;
    std::vector<uint8_t> visited(static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_),
                                 0U);
    GridCoord curr = start_;
    path.push_back(curr);
    visited[start_idx] = 1U;

    const int max_steps = width_ * height_;
    for (int step = 0; step < max_steps && !(curr == goal_); ++step) {
        GridCoord best_next = curr;
        float best_cost = kInf;

        for (const GridCoord& offset : kNeighbors) {
            const GridCoord nb{curr.gx + offset.gx, curr.gy + offset.gy};
            if (!in_bounds(nb.gx, nb.gy)) {
                continue;
            }
            const std::size_t nb_idx = linear_index(nb.gx, nb.gy);
            if (visited[nb_idx] != 0U) {
                continue;
            }
            const float step_cost = edge_cost(curr, nb);
            if (std::isinf(step_cost)) {
                continue;
            }
            const float nb_g = g_[nb_idx];
            if (std::isinf(nb_g)) {
                continue;
            }
            const float total = step_cost + nb_g;
            if (total < best_cost) {
                best_cost = total;
                best_next = nb;
            }
        }

        if (best_next == curr || std::isinf(best_cost)) {
            return {};
        }

        curr = best_next;
        visited[linear_index(curr.gx, curr.gy)] = 1U;
        path.push_back(curr);
    }

    if (!(curr == goal_)) {
        return {};
    }
    return path;
}

}  // namespace slam_core
