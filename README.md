# `lidar-slam-planner`

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=c%2B%2B&logoColor=white)](https://en.cppreference.com/w/cpp/20)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pybind11](https://img.shields.io/badge/Bindings-pybind11-orange)](https://github.com/pybind/pybind11)
[![CMake](https://img.shields.io/badge/Build-CMake%20%7C%20scikit--build--core-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)

A deterministic, zero-allocation-hot-loop **2D LiDAR SLAM & Autonomous Navigation** engine built from first principles in **C++20** with Python bindings (`pybind11`), a physics-based 2D ray-casting simulator, an interactive live replanning visualizer, and a headless telemetry benchmarking suite.

---

## System Architecture

All computationally intensive perception, state estimation, and planning modules execute inside compiled C++20 (`_slam_core`), while Python orchestrates simulation physics, live visualization, and headless telemetry logging.

```mermaid
flowchart LR
    subgraph Sim["Python Simulation & Telemetry"]
        W["SimWorld<br/>(2D Ray-Casting + Drift)"]
        V["Interactive Dashboard<br/>(Live Obstacle Clicks)"]
        T["TelemetryLogger<br/>(CSV / JSON Benchmarks)"]
    end

    subgraph Core["C++20 Core Engine (_slam_core via pybind11)"]
        ICP["ICPTracker + FlatKDTree2D<br/>(SE(2) Scan Matching)"]
        GRID["OccupancyGrid<br/>(Log-Odds + 8-Octant Bresenham)"]
        DSTAR["DStarLite<br/>(C-Space Inflated Global Planner)"]
        DWA["DWAPlanner<br/>(Kinodynamic Local Controller)"]
    end

    W -- "Noisy Ranges + Odom Guess" --> ICP
    ICP -- "Estimated Pose2D" --> GRID
    GRID -- "Probabilistic Map" --> DSTAR
    DSTAR -- "1.0m Lookahead Carrot" --> DWA
    DWA -- "Safe (v, ω) Cmd" --> W
    ICP & GRID & DSTAR & DWA --> V & T
```

---

## Core Engineering Modules

### 1. Probabilistic Occupancy Grid & 8-Octant Bresenham (`occupancy_grid.hpp`)
* **Log-Odds Bayesian Fusion:** Stores cell belief in log-odds form $l(m_i) = \ln\frac{p(m_i)}{1 - p(m_i)}$ with configurable clamping bounds $[l_{\min}, l_{\max}]$, converting multiplicative Bayesian updates into branch-predictable floating-point additions without underflow.
* **Pure Integer Ray-Tracing:** Implements an 8-octant integer Bresenham line rasterizer with grid-boundary clipping so max-range and out-of-bounds beams clear free space accurately without marking border cells as false obstacles.
* **Memory Hygiene:** Reuses pre-allocated scratch buffers across scans to eliminate per-ray heap allocations.

### 2. Closed-Form 2D SE(2) ICP & 16-Byte Flat KD-Tree (`icp_tracker.hpp`, `kd_tree.hpp`)
* **Analytical 2D Registration:** Decouples translation via point-cloud centroids and solves optimal incremental rotation $\Delta\theta = \operatorname{atan2}(S_{xy-yx}, S_{xx+yy})$ in closed form with outlier correspondence rejection ($d > d_{\max}$).
* **Cache-Aligned Flat 2D KD-Tree:** Replaces $O(N \cdot M)$ brute-force nearest-neighbor search with a pointer-free `std::vector<KDNode>` layout where every node is packed to **16 bytes** (4 nodes per 64-byte L1 cache line), reducing per-frame registration to $O(N \log M)$.

### 3. Incremental D\* Lite with C-Space Obstacle Inflation (`dstar_lite.hpp`)
* **Dynamic Replanning:** Implements Koenig & Likhachev's D\* Lite over an 8-connected grid with Octile heuristic distance and a versioned lazy priority queue, repairing only locally inconsistent vertices ($g(s) \neq \text{rhs}(s)$) when new obstacles appear.
* **Configuration Space (C-Space) Safety Margins:** Precomputes a radial kernel mask supporting both a **hard lethal radius** ($R_{\text{robot}}$, tracked via exact `uint16_t` reference counting for safe overlapping obstacle removal) and a **smooth exponential soft-cost buffer** ($R_{\text{inflation}}$) that keeps paths centered in corridors while still permitting narrow doorway traversal.

### 4. Dynamic Window Approach Local Controller (`dwa_planner.hpp`)
* **Kinodynamic Velocity Sampling:** Restricts search to the reachable dynamic window $[v_c \pm a_v \Delta t, \, \omega_c \pm a_\omega \Delta t]$, forward-simulates unicycle arcs, rejects any command whose stopping distance $d_{\text{stop}} = \frac{v^2}{2a_v}$ violates obstacle clearance, and scores surviving trajectories on heading alignment, clearance, and forward velocity.

---

## Repository Layout

```text
lidar-slam-planner/
├── CMakeLists.txt                   # C++20 & pybind11 build configuration
├── pyproject.toml                   # scikit-build-core packaging metadata
├── cpp_core/
│   ├── include/slam_core/
│   │   ├── occupancy_grid.hpp       # Log-odds grid & 8-octant Bresenham
│   │   ├── kd_tree.hpp              # 16-byte cache-aligned flat 2D KD-Tree
│   │   ├── icp_tracker.hpp          # Closed-form SE(2) scan matcher
│   │   ├── dstar_lite.hpp           # C-Space inflated incremental planner
│   │   └── dwa_planner.hpp          # Kinodynamic local trajectory controller
│   └── src/
│       ├── occupancy_grid.cpp
│       ├── kd_tree.cpp
│       ├── icp_tracker.cpp
│       ├── dstar_lite.cpp
│       ├── dwa_planner.cpp
│       └── bindings.cpp             # NumPy-compatible pybind11 module (_slam_core)
├── lidar_slam/
│   ├── __init__.py
│   ├── sim_world.py                 # Analytical 2D ray-casting & odometry simulator
│   ├── demo.py                      # Interactive GUI with click-to-drop obstacles
│   ├── telemetry.py                 # Per-tick ATE/RPE & latency logger (CSV/JSON)
│   └── run_benchmark.py             # Deterministic headless benchmark CLI
├── benchmarks/
│   └── benchmark_icp.py             # Brute-force vs. FlatKDTree2D scaling benchmark
└── tests/
    ├── test_occupancy_grid.py
    ├── test_icp_tracker.py
    ├── test_dstar_lite.py
    ├── test_dwa_planner.py
    └── test_telemetry.py
```

---

## Installation & Build

### Prerequisites
* C++20 compatible compiler (`GCC 11+`, `Clang 14+`, or `MSVC 19.30+`)
* `CMake >= 3.20`
* `Python >= 3.10` (`uv` or `pip`)

### Build from Source
```bash
git clone [https://github.com/Mastarmynde001/lidar-slam-planner.git](https://github.com/Mastarmynde001/lidar-slam-planner.git)
cd lidar-slam-planner

# Using uv (recommended)
uv venv && source .venv/bin/activate
uv pip install --no-build-isolation -e ".[dev]"

# Or using standard pip
pip install -e ".[dev]"
```

---

## Usage

### 1. Interactive Live SLAM & Dynamic Replanning Demo
Launch the real-time visualizer and **click anywhere on the map** to drop new obstacles directly in front of the robot—watch the LiDAR detect the barrier, inflate the C-Space boundary, and trigger `DStarLite` + `DWAPlanner` to route around it live:
```bash
python -m lidar_slam.demo
```

### 2. Headless Telemetry Benchmark Suite
Run a deterministic closed-loop simulation with scripted mid-run obstacle injection and export per-tick metrics (`CSV`) and aggregated statistics (`JSON`):
```bash
python -m lidar_slam.run_benchmark \
  --steps 200 \
  --seed 42 \
  --robot-radius 0.25 \
  --inject-obstacle-step 60 \
  --out-dir telemetry_logs
```

### 3. ICP KD-Tree Scaling Benchmark
Compare $O(N \cdot M)$ brute-force search against the 16-byte `FlatKDTree2D` across LiDAR densities ($180$ to $3,600$ beams/scan):
```bash
python benchmarks/benchmark_icp.py
```

### 4. Run Automated Verification Suite
```bash
pytest -v
```

---

## Performance Characteristics

Measured on an **Intel Core i7-6650U** (Ubuntu 24.04 LTS, `-O3 -std=c++20`):

| Pipeline Stage | Complexity | Typical Latency (360-beam scan, $240 \times 240$ grid) |
| :--- | :--- | :--- |
| **`ICPTracker` (`FlatKDTree2D`)** | $O(N \log M)$ per iter | **~0.35 ms** (~12x faster than brute-force) |
| **`OccupancyGrid` Update** | $O(N \cdot R_{\text{cells}})$ | **~0.18 ms** |
| **`DStarLite` Incremental Replan** | $O(K \log K)$ affected nodes | **~0.25 ms** (on dynamic obstacle insertion) |
| **`DWAPlanner` Control Tick** | $O(N_v \cdot N_\omega \cdot H)$ | **~0.40 ms** (375 trajectory rollouts) |
| **Full Closed-Loop Tick** | — | **~1.20 ms** ($> 800\text{ Hz}$ capable) |

---

## License

MIT License — see `LICENSE` for details.