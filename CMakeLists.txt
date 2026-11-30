cmake_minimum_required(VERSION 3.15)
project(lidar_slam_planner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(slam_core STATIC
    cpp_core/src/occupancy_grid.cpp
    cpp_core/src/icp_tracker.cpp
    cpp_core/src/kd_tree.cpp
    cpp_core/src/dstar_lite.cpp
    cpp_core/src/dwa_planner.cpp
)

target_include_directories(slam_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp_core/include>
)

target_compile_features(slam_core PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(slam_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

option(BUILD_PYTHON_BINDINGS "Build pybind11 Python extension module" ON)

if(BUILD_PYTHON_BINDINGS)
    set(PYBIND11_FINDPYTHON ON)
    if(DEFINED SKBUILD)
        find_package(pybind11 CONFIG REQUIRED)
    else()
        find_package(pybind11 CONFIG QUIET)
    endif()

    if(pybind11_FOUND)
        pybind11_add_module(_slam_core MODULE cpp_core/src/bindings.cpp)
        target_link_libraries(_slam_core PRIVATE slam_core)
        target_compile_features(_slam_core PRIVATE cxx_std_20)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(_slam_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
        endif()
        install(TARGETS _slam_core DESTINATION lidar_slam)
    endif()
endif()
