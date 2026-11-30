#include "slam_core/occupancy_grid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace slam_core {

OccupancyGrid::OccupancyGrid(const GridConfig& config) : config_(config) {
    if (config_.width <= 0 || config_.height <= 0) {
        throw std::invalid_argument("Grid width and height must be positive.");
    }
    if (!std::isfinite(config_.resolution) || config_.resolution <= 0.0F) {
        throw std::invalid_argument("Grid resolution must be finite and positive.");
    }
    if (!std::isfinite(config_.origin_x) || !std::isfinite(config_.origin_y)) {
        throw std::invalid_argument("Grid origin coordinates must be finite.");
    }
    if (!std::isfinite(config_.log_odds_min) || !std::isfinite(config_.log_odds_max) ||
        config_.log_odds_min > config_.log_odds_max) {
        throw std::invalid_argument("Invalid log-odds clamping bounds.");
    }

    const std::size_t total_cells =
        static_cast<std::size_t>(config_.width) * static_cast<std::size_t>(config_.height);
    log_odds_.assign(total_cells, 0.0F);
    ray_scratch_.reserve(
        static_cast<std::size_t>(config_.width) + static_cast<std::size_t>(config_.height) + 2U);
}

bool OccupancyGrid::in_bounds(int gx, int gy) const noexcept {
    return gx >= 0 && gx < config_.width && gy >= 0 && gy < config_.height;
}

std::size_t OccupancyGrid::linear_index(int gx, int gy) const noexcept {
    return static_cast<std::size_t>(gy) * static_cast<std::size_t>(config_.width) +
           static_cast<std::size_t>(gx);
}

std::optional<GridCoord> OccupancyGrid::world_to_grid(float wx, float wy) const {
    if (!std::isfinite(wx) || !std::isfinite(wy)) {
        return std::nullopt;
    }
    const int gx = static_cast<int>(std::floor((wx - config_.origin_x) / config_.resolution));
    const int gy = static_cast<int>(std::floor((wy - config_.origin_y) / config_.resolution));
    if (!in_bounds(gx, gy)) {
        return std::nullopt;
    }
    return GridCoord{gx, gy};
}

std::pair<float, float> OccupancyGrid::grid_to_world(int gx, int gy) const {
    const float wx = config_.origin_x + (static_cast<float>(gx) + 0.5F) * config_.resolution;
    const float wy = config_.origin_y + (static_cast<float>(gy) + 0.5F) * config_.resolution;
    return {wx, wy};
}

void OccupancyGrid::bresenham_line(GridCoord start,
                                   GridCoord end,
                                   std::vector<GridCoord>& out_cells) {
    out_cells.clear();

    const int dx = (end.gx >= start.gx) ? (end.gx - start.gx) : (start.gx - end.gx);
    const int dy = -((end.gy >= start.gy) ? (end.gy - start.gy) : (start.gy - end.gy));
    const int sx = (start.gx < end.gx) ? 1 : -1;
    const int sy = (start.gy < end.gy) ? 1 : -1;
    int err = dx + dy;

    int x = start.gx;
    int y = start.gy;
    while (true) {
        out_cells.push_back(GridCoord{x, y});
        if (x == end.gx && y == end.gy) {
            break;
        }
        const int e2 = 2 * err;
        if (e2 >= dy) {
            if (x == end.gx) {
                break;
            }
            err += dy;
            x += sx;
        }
        if (e2 <= dx) {
            if (y == end.gy) {
                break;
            }
            err += dx;
            y += sy;
        }
    }
}

void OccupancyGrid::add_log_odds(int gx, int gy, float delta) noexcept {
    if (!in_bounds(gx, gy)) {
        return;
    }
    const std::size_t idx = linear_index(gx, gy);
    log_odds_[idx] =
        std::clamp(log_odds_[idx] + delta, config_.log_odds_min, config_.log_odds_max);
}

void OccupancyGrid::update_ray(
    float sensor_x, float sensor_y, float hit_x, float hit_y, bool is_hit) {
    if (!std::isfinite(sensor_x) || !std::isfinite(sensor_y) ||
        !std::isfinite(hit_x) || !std::isfinite(hit_y)) {
        return;
    }

    const float min_x = config_.origin_x;
    const float max_x = config_.origin_x + static_cast<float>(config_.width) * config_.resolution;
    const float min_y = config_.origin_y;
    const float max_y = config_.origin_y + static_cast<float>(config_.height) * config_.resolution;

    const float dx = hit_x - sensor_x;
    const float dy = hit_y - sensor_y;

    float t0 = 0.0F;
    float t1 = 1.0F;
    const std::array<std::pair<float, float>, 4> edges = {{
        {-dx, sensor_x - min_x},
        {dx, max_x - sensor_x},
        {-dy, sensor_y - min_y},
        {dy, max_y - sensor_y},
    }};

    for (const auto& [p, q] : edges) {
        if (p == 0.0F) {
            if (q < 0.0F) {
                return;
            }
        } else {
            const float r = q / p;
            if (p < 0.0F) {
                if (r > t1) {
                    return;
                }
                if (r > t0) {
                    t0 = r;
                }
            } else {
                if (r < t0) {
                    return;
                }
                if (r < t1) {
                    t1 = r;
                }
            }
        }
    }

    if (t0 > t1) {
        return;
    }

    const bool endpoint_in_bounds = world_to_grid(hit_x, hit_y).has_value();
    const bool effective_is_hit = is_hit && endpoint_in_bounds && (t1 == 1.0F);

    const float cx0 = sensor_x + t0 * dx;
    const float cy0 = sensor_y + t0 * dy;
    const float cx1 = sensor_x + t1 * dx;
    const float cy1 = sensor_y + t1 * dy;

    const auto to_clamped_coord = [this](float wx, float wy) -> GridCoord {
        const int gx = std::clamp(
            static_cast<int>(std::floor((wx - config_.origin_x) / config_.resolution)),
            0,
            config_.width - 1);
        const int gy = std::clamp(
            static_cast<int>(std::floor((wy - config_.origin_y) / config_.resolution)),
            0,
            config_.height - 1);
        return GridCoord{gx, gy};
    };

    const GridCoord start = to_clamped_coord(cx0, cy0);
    const GridCoord end = to_clamped_coord(cx1, cy1);

    bresenham_line(start, end, ray_scratch_);
    if (ray_scratch_.empty()) {
        return;
    }

    const std::size_t free_count = ray_scratch_.size() - 1U;
    for (std::size_t i = 0; i < free_count; ++i) {
        add_log_odds(ray_scratch_[i].gx, ray_scratch_[i].gy, config_.log_odds_free);
    }

    const GridCoord& endpoint = ray_scratch_.back();
    add_log_odds(endpoint.gx,
                 endpoint.gy,
                 effective_is_hit ? config_.log_odds_occ : config_.log_odds_free);
}

void OccupancyGrid::update_scan(float robot_x,
                                float robot_y,
                                float robot_theta,
                                const std::vector<float>& ranges,
                                const std::vector<float>& angles,
                                float max_range) {
    if (ranges.size() != angles.size()) {
        throw std::invalid_argument("ranges and angles must have the same length.");
    }

    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const float range = ranges[i];
        if (std::isnan(range) || range <= 0.0F) {
            continue;
        }
        const bool is_hit = (range < max_range);
        const float effective_range = std::min(range, max_range);
        const float beam_angle = robot_theta + angles[i];
        const float hit_x = robot_x + effective_range * std::cos(beam_angle);
        const float hit_y = robot_y + effective_range * std::sin(beam_angle);
        update_ray(robot_x, robot_y, hit_x, hit_y, is_hit);
    }
}

float OccupancyGrid::log_odds_to_probability(float l) noexcept {
    if (l >= 0.0F) {
        return 1.0F / (1.0F + std::exp(-l));
    }
    return 1.0F - (1.0F / (1.0F + std::exp(l)));
}

float OccupancyGrid::get_log_odds(int gx, int gy) const {
    if (!in_bounds(gx, gy)) {
        throw std::out_of_range("Grid coordinates out of bounds.");
    }
    return log_odds_[linear_index(gx, gy)];
}

float OccupancyGrid::get_probability(int gx, int gy) const {
    return log_odds_to_probability(get_log_odds(gx, gy));
}

const std::vector<float>& OccupancyGrid::raw_log_odds() const noexcept {
    return log_odds_;
}

std::vector<float> OccupancyGrid::probability_grid() const {
    std::vector<float> probs(log_odds_.size());
    std::transform(log_odds_.cbegin(), log_odds_.cend(), probs.begin(), log_odds_to_probability);
    return probs;
}

void OccupancyGrid::reset() noexcept {
    std::fill(log_odds_.begin(), log_odds_.end(), 0.0F);
}

}  // namespace slam_core
