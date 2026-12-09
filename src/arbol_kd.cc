/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#include "build.hh"
#include "paralib.hh"
#include "periodic_cell.hh"
#include "repr.hh"
#include "search.hh"
#include "search_periodic_box.hh"
#include "search_periodic_cell.hh"
#include "type.hh"

#include <cstring>
#include <stdexcept>

#include <Eigen/Core>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace arbol_kd {
template <typename T, std::size_t Dim>
inline typename KDNode<T, Dim>::Ptr build_tree(const py::array_t<T> &points) {
  const auto &buf = points.request();
  if (buf.ndim == 1 && buf.shape[0] == 0) {
    return nullptr;
  }
  if (buf.ndim != 2 || buf.shape[1] != Dim) {
    throw std::invalid_argument("Expected shape (N, " + std::to_string(Dim) + ")");
  }
  const std::size_t N = buf.shape[0];
  const auto *data = static_cast<const char *>(buf.ptr);

  std::vector<typename KDNode<T, Dim>::Type> in;
  in.reserve(N);
  for (py::ssize_t i = 0; i < buf.shape[0]; ++i) {
    typename KDNode<T, Dim>::Type p;
    const auto *row = data + i * buf.strides[0];
    for (py::ssize_t j = 0; j < buf.shape[1]; ++j) {
      std::memcpy(&p[j], row + j * buf.strides[1], sizeof(T));
    }
    if (!p.allFinite()) {
      throw std::invalid_argument("Point coordinates must be finite");
    }
    in.emplace_back(p);
  }
  return build_tree_impl<T, Dim>(in.begin(), in.end(), 0);
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto k_nearest(const typename KDNode<T, Dim>::Ptr tree,
                      const py::EigenDRef<const Eigen::Vector<T, Dim>> query, std::size_t k) {
  if (!query.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  if (!tree || k == 0) {
    return Eigen::Matrix<T, Eigen::Dynamic, Dim>(0, Dim);
  }

  // Put root into the buffer to start the search
  typename BufferTrait<T, Dim>::Type buf;
  buf.emplace_back(tree, (tree->point - query).squaredNorm());

  // Perform the search
  k_nearest_impl<T, Dim, ExecutionPolicy>(tree, query, 0, k, buf);
  Eigen::Matrix<T, Eigen::Dynamic, Dim> ret(buf.size(), Dim);
  const auto fn = [](const typename BufferTrait<T, Dim>::ElementType &elem) {
    return elem.first->point;
  };

  static const ExecutionPolicy policy{};
  std::transform(policy, buf.begin(), buf.end(), ret.rowwise().begin(), fn);

  return ret;
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto v_k_nearest(const typename KDNode<T, Dim>::Ptr tree,
                        const py::EigenDRef<const Eigen::Matrix<T, Eigen::Dynamic, Dim>> queries,
                        std::size_t k) {
  if (!queries.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  std::vector<Eigen::Matrix<T, Eigen::Dynamic, Dim>> ret;
  ret.resize(static_cast<std::size_t>(queries.rows()));
  const auto fn = [&tree, k](const auto &query) {
    return k_nearest<T, Dim, ExecutionPolicy>(tree, query, k);
  };
  const auto &q_row = queries.rowwise();
  static const ExecutionPolicy policy{};
  std::transform(policy, q_row.begin(), q_row.end(), ret.begin(), fn);
  return ret;
}

template <typename T, std::size_t Dim>
void validate_box(const py::EigenDRef<const Box<T, Dim>> &box) {
  const auto widths = box.col(1) - box.col(0);
  if (!widths.allFinite() || (widths.array() <= T{0}).any()) {
    throw std::invalid_argument("Periodic box widths must be finite and positive");
  }
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto k_nearest_periodic(const typename KDNode<T, Dim>::Ptr tree,
                               const py::EigenDRef<const Eigen::Vector<T, Dim>> query,
                               const py::EigenDRef<const Box<T, Dim>> box, const size_t k) {
  validate_box<T, Dim>(box);
  if (!query.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  const auto buf = k_nearest_periodic_box_impl<T, Dim>(tree, query, box, k);
  Eigen::Matrix<T, Eigen::Dynamic, Dim> ret(buf.size(), Dim);
  const auto fn = [](const typename BufferTrait<T, Dim>::ElementType &elem) {
    return elem.first->point;
  };

  static const ExecutionPolicy policy{};
  std::transform(policy, buf.begin(), buf.end(), ret.rowwise().begin(), fn);

  return ret;
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto
v_k_nearest_periodic(const typename KDNode<T, Dim>::Ptr tree,
                     const py::EigenDRef<const Eigen::Matrix<T, Eigen::Dynamic, Dim>> queries,
                     const py::EigenDRef<const Box<T, Dim>> box, const size_t k) {
  validate_box<T, Dim>(box);
  if (!queries.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  std::vector<Eigen::Matrix<T, Eigen::Dynamic, Dim>> ret;
  ret.resize(static_cast<std::size_t>(queries.rows()));

  const auto fn = [&tree, &box, k](const auto &query) {
    return k_nearest_periodic<T, Dim, ExecutionPolicy>(tree, query, box, k);
  };

  const auto &q_row = queries.rowwise();
  static const ExecutionPolicy policy{};
  std::transform(policy, q_row.begin(), q_row.end(), ret.begin(), fn);

  return ret;
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto
clamp2periodic_box(const py::EigenDRef<const Eigen::Matrix<T, Eigen::Dynamic, Dim>> points,
                   const py::EigenDRef<const Box<T, Dim>> box) {
  validate_box<T, Dim>(box);
  if (!points.allFinite()) {
    throw std::invalid_argument("Point coordinates must be finite");
  }
  Eigen::Matrix<T, Eigen::Dynamic, Dim> ret(points.rows(), Dim);
  const auto fn = [&box](const Eigen::Vector<T, Dim> &point) {
    return clamp2periodic_box_impl<T, Dim>(point, box);
  };

  static const ExecutionPolicy policy{};
  std::transform(policy, points.rowwise().begin(), points.rowwise().end(), ret.rowwise().begin(),
                 fn);

  return ret;
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto clamp2nearest_points(
    const py::EigenDRef<const Eigen::Matrix<T, Eigen::Dynamic, Dim>> points,
    const py::EigenDRef<const Eigen::Vector<T, Dim>> query,
    const py::EigenDRef<const Box<T, Dim>> box) {
  Eigen::Matrix<T, Eigen::Dynamic, Dim> ret(points.rows(), Dim);
  const auto fn = [&query, &box](const Eigen::Vector<T, Dim> &point) {
    return clamp2nearest_box_impl<T, Dim>(point, query, box);
  };

  static const ExecutionPolicy policy{};
  std::transform(policy, points.rowwise().begin(), points.rowwise().end(), ret.rowwise().begin(),
                 fn);
  return ret;
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto clamp2nearest(const py::EigenDRef<const Eigen::Matrix<T, Eigen::Dynamic, Dim>> points,
                          const py::EigenDRef<const Eigen::Vector<T, Dim>> query,
                          const py::EigenDRef<const Box<T, Dim>> box) {
  validate_box<T, Dim>(box);
  if (!query.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  if (!points.allFinite()) {
    throw std::invalid_argument("Point coordinates must be finite");
  }
  return clamp2nearest_points<T, Dim, ExecutionPolicy>(points, query, box);
}

template <typename T, std::size_t Dim, class ExecutionPolicy = seq>
inline auto v_clamp2nearest(const std::vector<Eigen::Matrix<T, Eigen::Dynamic, Dim>> &points_list,
                            const py::EigenDRef<const Eigen::Vector<T, Dim>> query,
                            const py::EigenDRef<const Box<T, Dim>> box) {
  validate_box<T, Dim>(box);
  if (!query.allFinite()) {
    throw std::invalid_argument("Query coordinates must be finite");
  }
  for (const auto &points : points_list) {
    if (!points.allFinite()) {
      throw std::invalid_argument("Point coordinates must be finite");
    }
  }

  std::vector<Eigen::Matrix<T, Eigen::Dynamic, Dim>> ret(points_list.size());
  const auto fn = [&query, &box](const auto &points) {
    return clamp2nearest_points<T, Dim, ExecutionPolicy>(points, query, box);
  };

  static const ExecutionPolicy policy{};
  std::transform(policy, points_list.begin(), points_list.end(), ret.begin(), fn);

  return ret;
}
template <typename T, std::size_t Dim>
auto cell_neighbors(const KDNode<T, Dim> *tree, const Eigen::Vector<T, Dim> &query,
                    const NearestPeriodicCell<T, Dim> &cell, size_t k) {
  const auto neighbors = k_nearest_periodic_cell_impl<T, Dim>(tree, query, cell, k);
  Eigen::Matrix<T, Eigen::Dynamic, Dim> result(neighbors.size(), Dim);
  std::transform(neighbors.begin(), neighbors.end(), result.rowwise().begin(),
                 [](const auto &entry) {
                   return entry.first->point.transpose().eval();
                 });
  return result;
}

template <typename T, std::size_t Dim>
void bind_cell_operations(py::module_ &m) {
  using Tree = typename KDNode<T, Dim>::Ptr;
  using Vector = typename KDNode<T, Dim>::Type;
  using Points = Eigen::Matrix<T, Eigen::Dynamic, Dim>;
  using Cell = PeriodicCell<T, Dim>;
  using Matrix = typename Cell::Matrix;
  using NearestCell = NearestPeriodicCell<T, Dim>;

  m.def("_k_nearest_cell", [](const Tree &tree, const Vector &query, const Matrix &matrix, size_t k) {
    if (!query.allFinite()) {
      throw std::invalid_argument("Query coordinates must be finite");
    }
    const NearestCell cell(matrix);
    return cell_neighbors<T, Dim>(tree.get(), query, cell, k);
  });
  m.def("_v_k_nearest_cell",
        [](const Tree &tree, const Points &queries, const Matrix &matrix, size_t k) {
          const NearestCell cell(matrix);
          if (!queries.allFinite()) {
            throw std::invalid_argument("Query coordinates must be finite");
          }
          std::vector<Points> result;
          result.reserve(queries.rows());
          for (const auto &query : queries.rowwise()) {
            result.push_back(cell_neighbors<T, Dim>(tree.get(), query.transpose(), cell, k));
          }
          return result;
        });

  const auto clamp_to_nearest = [](const Points &points, const Vector &query, const NearestCell &cell) {
    if (!points.allFinite()) {
      throw std::invalid_argument("Point coordinates must be finite");
    }
    Points result(points.rows(), Dim);
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
      const Vector point = points.row(row).transpose();
      const Vector delta = cell.nearest_displacement(point, query);
      result.row(row) = ((point - query).array() == delta.array())
                            .select(point, query + delta)
                            .transpose();
    }
    return result;
  };
  m.def("_clamp2nearest_cell",
        [clamp_to_nearest](const Points &points, const Vector &query, const Matrix &matrix) {
          if (!query.allFinite()) {
            throw std::invalid_argument("Query coordinates must be finite");
          }
          return clamp_to_nearest(points, query, NearestCell(matrix));
        });
  m.def("_v_clamp2nearest_cell",
        [clamp_to_nearest](const std::vector<Points> &points_list, const Vector &query,
                           const Matrix &matrix) {
          const NearestCell cell(matrix);
          if (!query.allFinite()) {
            throw std::invalid_argument("Query coordinates must be finite");
          }
          std::vector<Points> result;
          result.reserve(points_list.size());
          for (const auto &points : points_list) {
            result.push_back(clamp_to_nearest(points, query, cell));
          }
          return result;
        });
  m.def("_clamp2periodic_cell", [](const Points &points, const Matrix &matrix, const Vector &origin) {
    const Cell cell(matrix);
    if (!points.allFinite() || !origin.allFinite()) {
      throw std::invalid_argument("Point and origin coordinates must be finite");
    }
    Points result(points.rows(), Dim);
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
      result.row(row) = cell.wrap(points.row(row).transpose(), origin).transpose();
    }
    return result;
  });
}

template <typename T, std::size_t Dim>
auto empty_queries(const py::array_t<T> &queries) {
  if (queries.ndim() != 1 || queries.shape(0) != 0) {
    throw std::invalid_argument("Expected query shape (N, " + std::to_string(Dim) + ")");
  }
  return std::vector<Eigen::Matrix<T, Eigen::Dynamic, Dim>>{};
}

template <typename T, std::size_t Dim>
void bind_empty_batch_overloads(py::module_ &m) {
  using Tree = typename KDNode<T, Dim>::Ptr;
  m.def("v_k_nearest",
        [](const Tree &, const py::array_t<T> &queries, std::size_t) {
          return empty_queries<T, Dim>(queries);
        },
        py::arg("tree"), py::arg("queries"), py::arg("k"));
  m.def("v_k_nearest_periodic",
        [](const Tree &, const py::array_t<T> &queries,
           const py::EigenDRef<const Box<T, Dim>> &box, std::size_t) {
          validate_box<T, Dim>(box);
          return empty_queries<T, Dim>(queries);
        },
        py::arg("tree"), py::arg("queries"), py::arg("box"), py::arg("k"));
}
} // namespace arbol_kd

static constexpr std::size_t MAX_DEPTH = 3;
using Tree3df64 = arbol_kd::KDNode<arbol_kd::f64, 3>;
using Tree2df64 = arbol_kd::KDNode<arbol_kd::f64, 2>;

PYBIND11_MODULE(arbol_kd, m) {
  m.doc() = "arbol_kd module"; // Optional module docstring
  // Define the 2D KD-tree class
  py::class_<Tree2df64, Tree2df64::Ptr>(m, "KDNode2D")
      .def(py::init<>())
      .def(
          "__repr__",
          [](const Tree2df64 &self, std::size_t max_depth) {
            return arbol_kd::repr(&self, "", max_depth);
          },
          py::arg("max_depth") = MAX_DEPTH);
  m.def("build_tree_2d", &arbol_kd::build_tree<arbol_kd::f64, 2>, py::arg("points"),
        py::return_value_policy::move);
  m.def("k_nearest", &arbol_kd::k_nearest<arbol_kd::f64, 2, arbol_kd::par_unseq>, py::arg("tree"),
        py::arg("query"), py::arg("k"), py::return_value_policy::move);
  m.def("v_k_nearest", &arbol_kd::v_k_nearest<arbol_kd::f64, 2, arbol_kd::par_unseq>,
        py::arg("tree"), py::arg("queries"), py::arg("k"), py::return_value_policy::move);
  // Periodic version
  m.def("k_nearest_periodic", &arbol_kd::k_nearest_periodic<arbol_kd::f64, 2, arbol_kd::par_unseq>,
        py::arg("tree"), py::arg("query"), py::arg("box"), py::arg("k"),
        py::return_value_policy::move);
  m.def("v_k_nearest_periodic",
        &arbol_kd::v_k_nearest_periodic<arbol_kd::f64, 2, arbol_kd::par_unseq>, py::arg("tree"),
        py::arg("queries"), py::arg("box"), py::arg("k"), py::return_value_policy::move);
  m.def("clamp2periodic_box", &arbol_kd::clamp2periodic_box<arbol_kd::f64, 2, arbol_kd::par_unseq>,
        py::arg("points"), py::arg("box"), py::return_value_policy::move);
  m.def("clamp2nearest", &arbol_kd::clamp2nearest<arbol_kd::f64, 2, arbol_kd::par_unseq>,
        py::arg("points"), py::arg("query"), py::arg("box"), py::return_value_policy::move);
  m.def("v_clamp2nearest", &arbol_kd::v_clamp2nearest<arbol_kd::f64, 2, arbol_kd::par_unseq>,
        py::arg("points_list"), py::arg("query"), py::arg("box"), py::return_value_policy::move);

  // Define the 3D KD-tree class
  py::class_<Tree3df64, Tree3df64::Ptr>(m, "KDNode3D")
      .def(py::init<>())
      .def(
          "__repr__",
          [](const Tree3df64 &self, std::size_t max_depth) {
            return arbol_kd::repr(&self, "", max_depth);
          },
          py::arg("max_depth") = MAX_DEPTH);
  m.def("build_tree_3d", &arbol_kd::build_tree<arbol_kd::f64, 3>, py::arg("points"),
        py::return_value_policy::move);
  m.def("k_nearest", &arbol_kd::k_nearest<arbol_kd::f64, 3, arbol_kd::par_unseq>, py::arg("tree"),
        py::arg("query"), py::arg("k"), py::return_value_policy::move);
  m.def("v_k_nearest", &arbol_kd::v_k_nearest<arbol_kd::f64, 3, arbol_kd::par_unseq>,
        py::arg("tree"), py::arg("queries"), py::arg("k"), py::return_value_policy::move);
  // Periodic version
  m.def("k_nearest_periodic", &arbol_kd::k_nearest_periodic<arbol_kd::f64, 3, arbol_kd::par_unseq>,
        py::arg("tree"), py::arg("query"), py::arg("box"), py::arg("k"),
        py::return_value_policy::move);
  m.def("v_k_nearest_periodic",
        &arbol_kd::v_k_nearest_periodic<arbol_kd::f64, 3, arbol_kd::par_unseq>, py::arg("tree"),
        py::arg("queries"), py::arg("box"), py::arg("k"), py::return_value_policy::move);
  m.def("clamp2periodic_box", &arbol_kd::clamp2periodic_box<arbol_kd::f64, 3, arbol_kd::par_unseq>,
        py::arg("points"), py::arg("box"), py::return_value_policy::move);
  m.def("clamp2nearest", &arbol_kd::clamp2nearest<arbol_kd::f64, 3, arbol_kd::par_unseq>,
        py::arg("points"), py::arg("query"), py::arg("box"), py::return_value_policy::move);
  m.def("v_clamp2nearest", &arbol_kd::v_clamp2nearest<arbol_kd::f64, 3, arbol_kd::par_unseq>,
        py::arg("points_list"), py::arg("query"), py::arg("box"), py::return_value_policy::move);

  arbol_kd::bind_cell_operations<arbol_kd::f64, 2>(m);
  arbol_kd::bind_cell_operations<arbol_kd::f64, 3>(m);

  // Try the dimensioned Eigen overloads before accepting a bare empty batch.
  arbol_kd::bind_empty_batch_overloads<arbol_kd::f64, 2>(m);
  arbol_kd::bind_empty_batch_overloads<arbol_kd::f64, 3>(m);
}
