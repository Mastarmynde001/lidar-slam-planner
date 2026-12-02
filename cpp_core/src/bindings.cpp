#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

#include "slam_core/dstar_lite.hpp"
#include "slam_core/dwa_planner.hpp"
#include "slam_core/icp_tracker.hpp"
#include "slam_core/occupancy_grid.hpp"

namespace py = pybind11;

namespace {

[[nodiscard]] std::vector<slam_core::Point2D> numpy_to_points(
    const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
    if (arr.ndim() != 2 || arr.shape(1) != 2) {
        throw std::invalid_argument("Point array must have shape (N, 2).");
    }
    const auto view = arr.unchecked<2>();
    const py::ssize_t n = view.shape(0);
    std::vector<slam_core::Point2D> points;
    points.reserve(static_cast<std::size_t>(n));
    for (py::ssize_t i = 0; i < n; ++i) {
        points.push_back(slam_core::Point2D{view(i, 0), view(i, 1)});
    }
    return points;
}

}  // namespace

PYBIND11_MODULE(_slam_core, m) {
    m.doc() = "C++20 SLAM core module: occupancy grid mapping & 2D ICP scan matching.";

    py::class_<slam_core::GridCoord>(m, "GridCoord")
        .def(py::init<int, int>(), py::arg("gx") = 0, py::arg("gy") = 0)
        .def_readwrite("gx", &slam_core::GridCoord::gx)
        .def_readwrite("gy", &slam_core::GridCoord::gy)
        .def("__eq__", &slam_core::GridCoord::operator==)
        .def("__repr__", [](const slam_core::GridCoord& c) {
            return "GridCoord(gx=" + std::to_string(c.gx) + ", gy=" + std::to_string(c.gy) + ")";
        });

    py::class_<slam_core::InflationConfig>(m, "InflationConfig")
        .def(py::init([](float resolution,
                         float robot_radius,
                         float inflation_radius,
                         float cost_weight,
                         float decay_rate) {
                 return slam_core::InflationConfig{
                     resolution, robot_radius, inflation_radius, cost_weight, decay_rate};
             }),
             py::arg("resolution") = 0.05F,
             py::arg("robot_radius") = 0.25F,
             py::arg("inflation_radius") = 0.55F,
             py::arg("cost_weight") = 5.0F,
             py::arg("decay_rate") = 8.0F)
        .def_readwrite("resolution", &slam_core::InflationConfig::resolution)
        .def_readwrite("robot_radius", &slam_core::InflationConfig::robot_radius)
        .def_readwrite("inflation_radius", &slam_core::InflationConfig::inflation_radius)
        .def_readwrite("cost_weight", &slam_core::InflationConfig::cost_weight)
        .def_readwrite("decay_rate", &slam_core::InflationConfig::decay_rate);

    py::class_<slam_core::DWAConfig>(m, "DWAConfig")
        .def(py::init([](float max_v, float min_v, float max_omega, float max_accel_v,
                         float max_accel_omega, float control_dt, float sim_horizon,
                         float sim_dt, int v_samples, int omega_samples, float weight_heading,
                         float weight_clearance, float weight_velocity) {
                 return slam_core::DWAConfig{max_v, min_v, max_omega, max_accel_v,
                                             max_accel_omega, control_dt, sim_horizon, sim_dt,
                                             v_samples, omega_samples, weight_heading,
                                             weight_clearance, weight_velocity};
             }),
             py::arg("max_v") = 1.0F,
             py::arg("min_v") = 0.0F,
             py::arg("max_omega") = 1.8F,
             py::arg("max_accel_v") = 1.5F,
             py::arg("max_accel_omega") = 3.0F,
             py::arg("control_dt") = 0.05F,
             py::arg("sim_horizon") = 1.5F,
             py::arg("sim_dt") = 0.1F,
             py::arg("v_samples") = 15,
             py::arg("omega_samples") = 25,
             py::arg("weight_heading") = 1.2F,
             py::arg("weight_clearance") = 1.0F,
             py::arg("weight_velocity") = 0.6F)
        .def_readwrite("max_v", &slam_core::DWAConfig::max_v)
        .def_readwrite("min_v", &slam_core::DWAConfig::min_v)
        .def_readwrite("max_omega", &slam_core::DWAConfig::max_omega)
        .def_readwrite("max_accel_v", &slam_core::DWAConfig::max_accel_v)
        .def_readwrite("max_accel_omega", &slam_core::DWAConfig::max_accel_omega)
        .def_readwrite("control_dt", &slam_core::DWAConfig::control_dt)
        .def_readwrite("sim_horizon", &slam_core::DWAConfig::sim_horizon)
        .def_readwrite("sim_dt", &slam_core::DWAConfig::sim_dt)
        .def_readwrite("v_samples", &slam_core::DWAConfig::v_samples)
        .def_readwrite("omega_samples", &slam_core::DWAConfig::omega_samples)
        .def_readwrite("weight_heading", &slam_core::DWAConfig::weight_heading)
        .def_readwrite("weight_clearance", &slam_core::DWAConfig::weight_clearance)
        .def_readwrite("weight_velocity", &slam_core::DWAConfig::weight_velocity);

    py::class_<slam_core::GridConfig>(m, "GridConfig")
        .def(py::init([](int width,
                         int height,
                         float resolution,
                         std::optional<float> origin_x,
                         std::optional<float> origin_y,
                         float log_odds_occ,
                         float log_odds_free,
                         float log_odds_min,
                         float log_odds_max) {
                 slam_core::GridConfig cfg;
                 cfg.width = width;
                 cfg.height = height;
                 cfg.resolution = resolution;
                 cfg.origin_x = origin_x.value_or(-(static_cast<float>(width) * resolution) / 2.0F);
                 cfg.origin_y = origin_y.value_or(-(static_cast<float>(height) * resolution) / 2.0F);
                 cfg.log_odds_occ = log_odds_occ;
                 cfg.log_odds_free = log_odds_free;
                 cfg.log_odds_min = log_odds_min;
                 cfg.log_odds_max = log_odds_max;
                 return cfg;
             }),
             py::arg("width") = 100,
             py::arg("height") = 100,
             py::arg("resolution") = 0.05F,
             py::arg("origin_x") = std::nullopt,
             py::arg("origin_y") = std::nullopt,
             py::arg("log_odds_occ") = 0.85F,
             py::arg("log_odds_free") = -0.45F,
             py::arg("log_odds_min") = -5.0F,
             py::arg("log_odds_max") = 5.0F)
        .def_readwrite("width", &slam_core::GridConfig::width)
        .def_readwrite("height", &slam_core::GridConfig::height)
        .def_readwrite("resolution", &slam_core::GridConfig::resolution)
        .def_readwrite("origin_x", &slam_core::GridConfig::origin_x)
        .def_readwrite("origin_y", &slam_core::GridConfig::origin_y)
        .def_readwrite("log_odds_occ", &slam_core::GridConfig::log_odds_occ)
        .def_readwrite("log_odds_free", &slam_core::GridConfig::log_odds_free)
        .def_readwrite("log_odds_min", &slam_core::GridConfig::log_odds_min)
        .def_readwrite("log_odds_max", &slam_core::GridConfig::log_odds_max);

    py::class_<slam_core::OccupancyGrid>(m, "OccupancyGrid")
        .def(py::init<const slam_core::GridConfig&>(), py::arg("config") = slam_core::GridConfig{})
        .def_property_readonly("config", &slam_core::OccupancyGrid::config)
        .def_property_readonly("width", &slam_core::OccupancyGrid::width)
        .def_property_readonly("height", &slam_core::OccupancyGrid::height)
        .def_property_readonly("resolution", &slam_core::OccupancyGrid::resolution)
        .def_property_readonly("origin_x", &slam_core::OccupancyGrid::origin_x)
        .def_property_readonly("origin_y", &slam_core::OccupancyGrid::origin_y)
        .def("world_to_grid",
             &slam_core::OccupancyGrid::world_to_grid,
             py::arg("wx"),
             py::arg("wy"))
        .def("grid_to_world",
             &slam_core::OccupancyGrid::grid_to_world,
             py::arg("gx"),
             py::arg("gy"))
        .def("in_bounds",
             &slam_core::OccupancyGrid::in_bounds,
             py::arg("gx"),
             py::arg("gy"))
        .def_static("bresenham_line",
                    [](slam_core::GridCoord start, slam_core::GridCoord end) {
                        std::vector<slam_core::GridCoord> out;
                        slam_core::OccupancyGrid::bresenham_line(start, end, out);
                        return out;
                    },
                    py::arg("start"),
                    py::arg("end"))
        .def("update_ray",
             &slam_core::OccupancyGrid::update_ray,
             py::arg("sensor_x"),
             py::arg("sensor_y"),
             py::arg("hit_x"),
             py::arg("hit_y"),
             py::arg("is_hit") = true)
        .def("update_scan",
             &slam_core::OccupancyGrid::update_scan,
             py::arg("robot_x"),
             py::arg("robot_y"),
             py::arg("robot_theta"),
             py::arg("ranges"),
             py::arg("angles"),
             py::arg("max_range"))
        .def("get_log_odds",
             &slam_core::OccupancyGrid::get_log_odds,
             py::arg("gx"),
             py::arg("gy"))
        .def("get_probability",
             &slam_core::OccupancyGrid::get_probability,
             py::arg("gx"),
             py::arg("gy"))
        .def("raw_log_odds",
             [](const py::object& self_obj) {
                 const auto& self = self_obj.cast<const slam_core::OccupancyGrid&>();
                 const std::array<py::ssize_t, 2> shape{self.height(), self.width()};
                 const std::array<py::ssize_t, 2> strides{
                     static_cast<py::ssize_t>(self.width()) *
                         static_cast<py::ssize_t>(sizeof(float)),
                     static_cast<py::ssize_t>(sizeof(float))};
                 py::array_t<float> arr(shape, strides, self.raw_log_odds().data(), self_obj);
                 arr.attr("setflags")(py::arg("write") = false);
                 return arr;
             })
        .def("probability_grid",
             [](const slam_core::OccupancyGrid& self) {
                 const std::vector<float> probs = self.probability_grid();
                 const std::array<py::ssize_t, 2> shape{self.height(), self.width()};
                 py::array_t<float> arr(shape);
                 std::copy(probs.cbegin(), probs.cend(), arr.mutable_data());
                 return arr;
             })
        .def("reset", &slam_core::OccupancyGrid::reset);

    py::class_<slam_core::Point2D>(m, "Point2D")
        .def(py::init<float, float>(), py::arg("x") = 0.0F, py::arg("y") = 0.0F)
        .def_readwrite("x", &slam_core::Point2D::x)
        .def_readwrite("y", &slam_core::Point2D::y)
        .def("__eq__", &slam_core::Point2D::operator==)
        .def("__repr__", [](const slam_core::Point2D& p) {
            return "Point2D(x=" + std::to_string(p.x) + ", y=" + std::to_string(p.y) + ")";
        });

    py::class_<slam_core::FlatKDTree2D>(m, "FlatKDTree2D")
        .def(py::init<>())
        .def("build", &slam_core::FlatKDTree2D::build, py::arg("points"))
        .def_property_readonly("size", &slam_core::FlatKDTree2D::size)
        .def("nearest_neighbor", [](const slam_core::FlatKDTree2D& tree,
                                     const slam_core::Point2D& query) {
            float distance = 0.0F;
            const auto point = tree.nearest_neighbor(query, distance);
            return py::make_tuple(point, distance);
        }, py::arg("query"));

    py::class_<slam_core::Pose2D>(m, "Pose2D")
        .def(py::init<float, float, float>(),
             py::arg("x") = 0.0F,
             py::arg("y") = 0.0F,
             py::arg("theta") = 0.0F)
        .def_readwrite("x", &slam_core::Pose2D::x)
        .def_readwrite("y", &slam_core::Pose2D::y)
        .def_readwrite("theta", &slam_core::Pose2D::theta)
        .def("transform_point", &slam_core::Pose2D::transform_point, py::arg("p"))
        .def("compose", &slam_core::Pose2D::compose, py::arg("other"))
        .def("inverse", &slam_core::Pose2D::inverse)
        .def("__eq__", &slam_core::Pose2D::operator==)
        .def("__repr__", [](const slam_core::Pose2D& p) {
            return "Pose2D(x=" + std::to_string(p.x) + ", y=" + std::to_string(p.y) +
                   ", theta=" + std::to_string(p.theta) + ")";
        });

    py::class_<slam_core::TrajectorySample>(m, "TrajectorySample")
        .def_readonly("x", &slam_core::TrajectorySample::x)
        .def_readonly("y", &slam_core::TrajectorySample::y)
        .def_readonly("theta", &slam_core::TrajectorySample::theta)
        .def_readonly("time", &slam_core::TrajectorySample::time);

    py::class_<slam_core::VelocityCmd>(m, "VelocityCmd")
        .def_readonly("v", &slam_core::VelocityCmd::v)
        .def_readonly("omega", &slam_core::VelocityCmd::omega)
        .def_property_readonly("trajectory", [](const slam_core::VelocityCmd& command) {
            return std::vector<slam_core::TrajectorySample>(
                command.trajectory.begin(),
                command.trajectory.begin() + static_cast<std::ptrdiff_t>(command.trajectory_size));
        });

    py::class_<slam_core::DWAPlanner>(m, "DWAPlanner")
        .def(py::init<const slam_core::DWAConfig&>(), py::arg("config") = slam_core::DWAConfig{})
        .def_property_readonly("config", &slam_core::DWAPlanner::config)
        .def("compute_velocity",
             &slam_core::DWAPlanner::compute_velocity,
             py::arg("pose"),
             py::arg("curr_v"),
             py::arg("curr_omega"),
             py::arg("local_goal"),
             py::arg("planner"),
             py::arg("grid"));

    py::class_<slam_core::ICPConfig>(m, "ICPConfig")
        .def(py::init([](int max_iterations,
                         float max_correspondence_dist,
                         float translation_tolerance,
                         float rotation_tolerance,
                         int min_correspondences,
                         bool use_kd_tree) {
                 return slam_core::ICPConfig{
                     max_iterations,
                     max_correspondence_dist,
                     translation_tolerance,
                     rotation_tolerance,
                     min_correspondences,
                     use_kd_tree,
                 };
             }),
             py::arg("max_iterations") = 30,
             py::arg("max_correspondence_dist") = 0.5F,
             py::arg("translation_tolerance") = 1e-4F,
             py::arg("rotation_tolerance") = 1e-4F,
             py::arg("min_correspondences") = 10,
             py::arg("use_kd_tree") = true)
        .def_readwrite("max_iterations", &slam_core::ICPConfig::max_iterations)
        .def_readwrite("max_correspondence_dist", &slam_core::ICPConfig::max_correspondence_dist)
        .def_readwrite("translation_tolerance", &slam_core::ICPConfig::translation_tolerance)
        .def_readwrite("rotation_tolerance", &slam_core::ICPConfig::rotation_tolerance)
        .def_readwrite("min_correspondences", &slam_core::ICPConfig::min_correspondences)
        .def_readwrite("use_kd_tree", &slam_core::ICPConfig::use_kd_tree);

    py::class_<slam_core::ICPResult>(m, "ICPResult")
        .def_readonly("transform", &slam_core::ICPResult::transform)
        .def_readonly("converged", &slam_core::ICPResult::converged)
        .def_readonly("iterations", &slam_core::ICPResult::iterations)
        .def_readonly("mean_squared_error", &slam_core::ICPResult::mean_squared_error)
        .def_readonly("inlier_count", &slam_core::ICPResult::inlier_count);

    py::class_<slam_core::ICPTracker>(m, "ICPTracker")
        .def(py::init<const slam_core::ICPConfig&>(), py::arg("config") = slam_core::ICPConfig{})
        .def_property_readonly("config", &slam_core::ICPTracker::config)
        .def_static("polar_to_cartesian",
                    &slam_core::ICPTracker::polar_to_cartesian,
                    py::arg("ranges"),
                    py::arg("angles"),
                    py::arg("max_range"))
        .def("align",
             py::overload_cast<const std::vector<slam_core::Point2D>&,
                               const std::vector<slam_core::Point2D>&,
                               const slam_core::Pose2D&>(&slam_core::ICPTracker::align),
             py::arg("source"),
             py::arg("target"),
             py::arg("initial_guess") = slam_core::Pose2D{})
        .def("align",
             [](slam_core::ICPTracker& self,
                const py::array_t<float, py::array::c_style | py::array::forcecast>& source,
                const py::array_t<float, py::array::c_style | py::array::forcecast>& target,
                const slam_core::Pose2D& initial_guess) {
                 return self.align(numpy_to_points(source), numpy_to_points(target), initial_guess);
             },
             py::arg("source"),
             py::arg("target"),
             py::arg("initial_guess") = slam_core::Pose2D{});

    py::class_<slam_core::DStarLite>(m, "DStarLite")
        .def(py::init<int, int, const slam_core::InflationConfig&>(),
             py::arg("width"),
             py::arg("height"),
             py::arg("inflation") = slam_core::InflationConfig{})
        .def_property_readonly("width", &slam_core::DStarLite::width)
        .def_property_readonly("height", &slam_core::DStarLite::height)
        .def_property_readonly("start", &slam_core::DStarLite::start)
        .def_property_readonly("goal", &slam_core::DStarLite::goal)
        .def_property_readonly("last_expanded_count", &slam_core::DStarLite::last_expanded_count)
        .def("initialize",
             &slam_core::DStarLite::initialize,
             py::arg("start"),
             py::arg("goal"))
        .def("set_obstacle",
             &slam_core::DStarLite::set_obstacle,
             py::arg("gx"),
             py::arg("gy"),
             py::arg("is_blocked"))
        .def("sync_from_occupancy_grid",
             &slam_core::DStarLite::sync_from_occupancy_grid,
             py::arg("grid"),
             py::arg("occ_threshold") = 0.80F)
        .def("update_start",
             &slam_core::DStarLite::update_start,
             py::arg("new_start"))
        .def("compute_shortest_path", &slam_core::DStarLite::compute_shortest_path)
        .def("extract_path", &slam_core::DStarLite::extract_path)
        .def("in_bounds",
             &slam_core::DStarLite::in_bounds,
             py::arg("gx"),
             py::arg("gy"))
        .def("is_blocked",
             &slam_core::DStarLite::is_blocked,
             py::arg("gx"),
             py::arg("gy"))
        .def("lethal_ref_count",
             &slam_core::DStarLite::lethal_ref_count,
             py::arg("gx"),
             py::arg("gy"))
        .def("cell_penalty",
             &slam_core::DStarLite::cell_penalty,
             py::arg("gx"),
             py::arg("gy"))
        .def("inflated_cost_grid", [](const slam_core::DStarLite& self) {
            const std::vector<float> grid = self.inflated_cost_grid();
            const std::array<py::ssize_t, 2> shape{self.height(), self.width()};
            py::array_t<float> arr(shape);
            std::copy(grid.cbegin(), grid.cend(), arr.mutable_data());
            return arr;
        })
        .def("cell_penalty_grid", [](const slam_core::DStarLite& self) {
            const std::vector<float> grid = self.cell_penalty_grid();
            const std::array<py::ssize_t, 2> shape{self.height(), self.width()};
            py::array_t<float> arr(shape);
            std::copy(grid.cbegin(), grid.cend(), arr.mutable_data());
            return arr;
        });
}
