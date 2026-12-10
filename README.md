# arbol-KD 🇪🇸

**arbol-kd** is a high-performance KD-tree library designed for use from Python, with a core implementation in C++ for speed and efficiency. The library supports both standard and periodic boundary conditions, making it suitable for scientific computing, computational physics, and materials science applications where periodicity is essential.

## Features

- **Fast KD-tree construction and search** using optimized C++ code.
- **Python interface** via [pybind11](https://github.com/pybind/pybind11).
- **Support for periodic boundary conditions** in nearest neighbor and k-nearest neighbor queries.
- **2D and 3D KD-tree support**.
- **NumPy integration** for seamless data handling.

## Requirements
- Python 3.10 or later
- NumPy
- C++ compiler with C++17 support
- pybind11
- CMake
- Eigen3

## Installation
You can install arbol-kd using pip (after building the wheel):
```sh
pip install git+https://github.com/MaterialsModellingLab/arbol-kd.git
```

### Optional CPU parallelism

On Linux and macOS, arbol-kd can use a compatible oneTBB runtime for batch
operations. It first tries the system library search path, including any paths
configured by a cluster module, then checks for a runtime installed by
`pip install tbb` where that distribution provides a compatible wheel.
If neither runtime can be loaded, arbol-kd uses serial execution with the same
Python API.

On Linux and macOS, CMake fetches oneTBB 2021.9 headers to build the parallel
backend; this requires network access during the build. The oneTBB runtime is not
built or bundled. At runtime, a library with interface version 12090 or newer
must be available from the system or a pip-installed distribution; otherwise
arbol-kd uses serial execution. Use `akd.tbb.is_available()` to check whether
the parallel backend is active in the current process.

## Usage

Coordinate inputs such as points, queries, and periodic boxes accept NumPy arrays
or Python lists of the same shape. Search and clamping return NumPy arrays, with
batch operations returning a list of arrays. Building a tree from `[]` returns
`None`. Batch nearest-neighbor searches with `queries=[]` return `[]`. Periodic
boxes must have a finite, positive width on every axis. Coordinates used for tree
construction, search, and clamping must be finite.

```python
import arbol_kd as akd
import numpy as np

# Generate random 3D points
points = np.random.rand(10000, 3)
tree = akd.build_tree_3d(points)

# Query point
query = [0.5, 0.5, 0.5]

# Find k-nearest neighbors
k_nearest = akd.k_nearest(tree, query, k=10)

# Define a periodic box: shape (3, 2), columns are [min, max] for each axis
box = [[0, 1], [0, 1], [0, 1]]

# Periodic k-nearest neighbor search
k_nearest_pbc = akd.k_nearest_periodic(tree, query, box, k=10)

# Clamp points into the periodic box
clamped_points = akd.clamp2periodic_box(points, box)
```

### Skewed periodic cells

Pass a square `cell` matrix with the lattice vectors as **columns** in
Cartesian coordinates. The matrix must have finite, linearly independent
vectors. The search functions (`k_nearest_periodic`, `v_k_nearest_periodic`)
and nearest-image functions (`clamp2nearest`, `v_clamp2nearest`) require
exactly one of `box` or `cell`. Search results contain the stored coordinates,
ordered by the Euclidean distance to each point's nearest periodic image.

Cell searches evaluate the nearest image of every stored point for each query.
The `box` argument uses KD-tree pruning for axis-aligned rectangular boxes.

```python
# Hexagonal cell with a 120-degree angle between the first two lattice vectors
cell = [[1.0, -0.5, 0.0], [0.0, np.sqrt(3) / 2, 0.0], [0.0, 0.0, 1.6]]
neighbors = akd.k_nearest_periodic(tree, query, k=10, cell=cell)
nearest_images = akd.clamp2nearest(neighbors, query, cell=cell)

# Wrap points into the cell with fractional coordinates in [0, 1).
wrapped = akd.clamp2periodic_cell(points, cell=cell, origin=[0, 0, 0])
```

`origin` defaults to the Cartesian zero vector. It sets the location of the
fundamental cell for wrapping.

## Benchmark
![Benchmark Results](./media/bench_k_nearest.svg)
