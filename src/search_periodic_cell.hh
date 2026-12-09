/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_SEARCH_PERIODIC_CELL_HH
#define ARBOL_KD_SEARCH_PERIODIC_CELL_HH

#include "build.hh"
#include "search.hh"
#include "search_periodic_box.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/LU>
#include <Eigen/QR>

namespace arbol_kd {
template <typename T, size_t Dim>
class PeriodicCell {
public:
  using Vector = typename KDNode<T, Dim>::Type;
  using Matrix = Eigen::Matrix<T, Dim, Dim>;

  explicit PeriodicCell(const Matrix &cell) : cell_(cell) {
    if (!cell_.allFinite()) {
      throw std::invalid_argument("Periodic cell vectors must be finite");
    }
    inverse_ = cell_inverse(cell_);
    const Vector widths = cell_.colwise().stableNorm().transpose();
    const Matrix axes = cell_.array().rowwise() / widths.transpose().array();
    const Matrix gram = axes.transpose() * axes;
    orthogonal_ = (gram - gram.diagonal().asDiagonal().toDenseMatrix()).isZero(T{0});
    if (orthogonal_) {
      ordered_cell_ = cell_;
      search_inverse_ = inverse_;
      to_search_axes_ = axes.transpose();
      triangular_ = widths.asDiagonal();
      return;
    }

    // Start the enumeration with the longest basis vectors so a tight
    // distance bound can eliminate branches before visiting the short axes.
    const Matrix reduced = reduce_basis(cell_);
    const Vector reduced_widths = reduced.colwise().stableNorm().transpose();
    std::array<Eigen::Index, Dim> order;
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      order[axis] = axis;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&reduced_widths](auto a, auto b) { return reduced_widths[a] < reduced_widths[b]; });
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      ordered_cell_.col(axis) = reduced.col(order[axis]);
    }
    search_inverse_ = cell_inverse(ordered_cell_);
    const auto qr = ordered_cell_.householderQr();
    to_search_axes_ = qr.householderQ().transpose();
    triangular_ = qr.matrixQR().template triangularView<Eigen::Upper>();
  }

  bool orthogonal() const { return orthogonal_; }
  const Matrix &matrix() const { return cell_; }

  Vector wrap(const Vector &delta) const {
    const Vector fractional = inverse_ * delta;
    // Recompute fractional coordinates near zero so a lattice translation
    // does not turn a point on a lower face into a point on the upper face.
    const Vector residual = delta - cell_ * fractional.array().round().matrix();
    const Vector remainder = inverse_ * residual;
    const Vector tolerance = T{Dim} * std::numeric_limits<T>::epsilon() *
                             (inverse_.cwiseAbs() * residual.cwiseAbs());
    Vector wrapped = (remainder.array() - remainder.array().floor()).matrix();
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      if (std::abs(remainder[axis]) <= tolerance[axis] || wrapped[axis] == T{1}) {
        wrapped[axis] = T{0};
      }
    }
    return cell_ * wrapped;
  }

  Vector center(const Vector &delta) const {
    const Vector fractional = search_inverse_ * delta;
    return delta - ordered_cell_ * fractional.array().round().matrix();
  }

  // Project the Cartesian subtree box into the orthonormal QR coordinates.
  // The projected box encloses it, so distances to that box are lower bounds.
  template <class Visit>
  void visit_images(const Vector &query, const Vector &lower, const Vector &upper, T radius,
                    Visit visit) const {
    const Vector half_width = (upper - lower) * T{0.5};
    const Vector middle = to_search_axes_ * (lower - query + half_width);
    const Vector extent = to_search_axes_.cwiseAbs() * half_width;
    Vector index = Vector::Zero();
    const auto enumerate = [&](auto &self, Eigen::Index axis, T remaining) -> void {
      if (axis < 0) {
        if ((index.array() != T{0}).any()) {
          visit(Vector(query + ordered_cell_ * index));
        }
        return;
      }

      // Row 'axis' depends only on this index and the indices already set.
      const auto row = triangular_.row(axis).tail(Dim - axis - 1);
      const auto tail = index.tail(Dim - axis - 1);
      const T offset = row.dot(tail);
      const T target = middle[axis] - offset;
      const T width = extent[axis];
      const T padding = T{32} * std::numeric_limits<T>::epsilon() *
                        (std::abs(middle[axis]) + row.cwiseAbs().dot(tail.cwiseAbs()) + width +
                         radius);
      remaining += padding;
      const T a = (target - width - remaining) / triangular_(axis, axis);
      const T b = (target + width + remaining) / triangular_(axis, axis);
      const T first = std::ceil(std::min(a, b));
      const T last = std::floor(std::max(a, b));
      constexpr T max_index = T{1} / std::numeric_limits<T>::epsilon();
      if (!std::isfinite(first) || !std::isfinite(last) || std::abs(first) > max_index ||
          std::abs(last) > max_index) {
        throw std::overflow_error("Periodic cell image range is too large");
      }

      for (auto n = static_cast<std::int64_t>(first); n <= static_cast<std::int64_t>(last); ++n) {
        index[axis] = static_cast<T>(n);
        const T gap = std::max(T{0}, std::abs(triangular_(axis, axis) * index[axis] - target) - width);
        if (gap <= remaining) {
          const T ratio = remaining > T{0} ? gap / remaining : T{0};
          self(self, axis - 1, remaining * std::sqrt((T{1} - ratio) * (T{1} + ratio)));
        }
      }
    };
    enumerate(enumerate, Dim - 1, radius);
  }

  Vector nearest_delta(const Vector &delta) const {
    const Vector centered = center(delta);
    if (orthogonal_) {
      return centered;
    }
    Vector best = centered;
    T distance = best.stableNorm();
    visit_images(centered, Vector::Zero(), Vector::Zero(), distance, [&](const Vector &image) {
      const T candidate = image.stableNorm();
      if (candidate < distance) {
        distance = candidate;
        best = image;
      }
    });
    return best;
  }

private:
  static Matrix cell_inverse(const Matrix &matrix) {
    // Check rank after removing differences in basis vector lengths.
    const Vector scales = matrix.cwiseAbs().colwise().maxCoeff().transpose();
    if ((scales.array() == T{0}).any()) {
      throw std::invalid_argument("Periodic cell vectors must be linearly independent");
    }
    const Matrix scaled = matrix.array().rowwise() / scales.transpose().array();
    const auto lu = scaled.fullPivLu();
    if (!lu.isInvertible()) {
      throw std::invalid_argument("Periodic cell vectors must be linearly independent");
    }
    Matrix inverse = lu.inverse();
    inverse.array().colwise() /= scales.array();
    if (!inverse.allFinite()) {
      throw std::invalid_argument("Periodic cell inverse is too large");
    }
    return inverse;
  }

  static Matrix reduce_basis(Matrix basis) {
    // Integer column subtractions preserve the lattice. Accept only a
    // meaningful decrease in length so ties and roundoff cannot cycle.
    constexpr T min_decrease = T{8} * std::numeric_limits<T>::epsilon();
    for (int pass = 0; pass < 32; ++pass) {
      bool shortened = false;
      for (Eigen::Index i = 0; i < Dim; ++i) {
        for (Eigen::Index j = 0; j < Dim; ++j) {
          if (i == j) {
            continue;
          }
          const T length = basis.col(j).stableNorm();
          const Vector axis = basis.col(j) / length;
          const T multiple = std::round(axis.dot(basis.col(i) / length));
          if (!std::isfinite(multiple) || multiple == T{0}) {
            continue;
          }
          const Vector candidate = basis.col(i) - multiple * basis.col(j);
          const T candidate_length = candidate.stableNorm();
          if (candidate_length > T{0} &&
              candidate_length < basis.col(i).stableNorm() * (T{1} - min_decrease)) {
            basis.col(i) = candidate;
            shortened = true;
          }
        }
      }
      if (!shortened) {
        break;
      }
    }
    return basis;
  }

  Matrix cell_;
  Matrix inverse_;
  Matrix ordered_cell_;
  Matrix search_inverse_;
  Matrix to_search_axes_;
  Matrix triangular_;
  bool orthogonal_;
};

template <typename T, size_t Dim>
struct PeriodicCellTree {
  using Node = KDNode<T, Dim>;
  using Vector = typename Node::Type;
  using Matrix = typename PeriodicCell<T, Dim>::Matrix;
  using Buffer = typename BufferTrait<T, Dim>::Type;

  Matrix cell;
  Matrix rotation;
  std::optional<Box<T, Dim>> box;
  typename Node::Ptr tree;
  bool two_cosets;

  Buffer search_rectangular(const Vector &wrapped_query, size_t k) const {
    const Vector rotated = rotation * wrapped_query;
    auto first = k_nearest_periodic_box_impl<T, Dim>(tree, rotated, *box, k);
    if (!two_cosets) {
      return first;
    }
    Vector shift = box->col(1) / T{2};
    if constexpr (Dim == 3) {
      shift[2] = T{0};
    }

    // The original lattice is the union of the rectangular sublattice
    // and its translate by half of each of the two basal side lengths.
    auto second = k_nearest_periodic_box_impl<T, Dim>(tree, rotated + shift, *box, k);
    first.merge(second, [](const auto &a, const auto &b) { return a.second < b.second; });
    std::unordered_set<const Node *> seen;
    Buffer result;
    while (!first.empty() && result.size() < k) {
      if (seen.insert(first.front().first.get()).second) {
        result.splice(result.end(), first, first.begin());
      } else {
        first.pop_front();
      }
    }
    return result;
  }
};

template <typename T, size_t Dim>
void collect_cell_points(const KDNode<T, Dim> *node, const PeriodicCell<T, Dim> &cell,
                         const typename PeriodicCell<T, Dim>::Matrix &rotation,
                         std::vector<BuildPoint<T, Dim>> &points) {
  if (!node) {
    return;
  }
  points.push_back({rotation * cell.center(node->point), node});
  collect_cell_points<T, Dim>(node->left.get(), cell, rotation, points);
  collect_cell_points<T, Dim>(node->right.get(), cell, rotation, points);
}

template <typename T, size_t Dim>
const PeriodicCellTree<T, Dim> *
periodic_cell_tree(const typename KDNode<T, Dim>::Ptr &tree, const PeriodicCell<T, Dim> &cell) {
  const auto &matrix = cell.matrix();
  using CachedTree = PeriodicCellTree<T, Dim>;
  using Vector = typename CachedTree::Vector;
  using Matrix = typename CachedTree::Matrix;
  if (!tree) {
    return nullptr;
  }
  // These bindings hold the GIL throughout the lookup, build, and search.
  if (tree->periodic_cell && tree->periodic_cell->cell == matrix) {
    return tree->periodic_cell.get();
  }

  const auto cache = [&](const Matrix &rotation, std::optional<Box<T, Dim>> box,
                         bool two_cosets) -> const CachedTree * {
    std::vector<BuildPoint<T, Dim>> points;
    collect_cell_points<T, Dim>(tree.get(), cell, rotation, points);
    if (std::any_of(points.begin(), points.end(),
                    [](const auto &point) { return !point.point.allFinite(); })) {
      throw std::overflow_error("Periodic cell point coordinates are too large");
    }
    tree->periodic_cell = std::make_shared<CachedTree>(CachedTree{
        matrix, rotation, box, build_tree_impl<T, Dim>(points.begin(), points.end(), 0), two_cosets});
    return tree->periodic_cell.get();
  };

  const auto cache_rectangular = [&](Matrix axes, bool two_cosets) -> const CachedTree * {
    const Vector widths = axes.colwise().stableNorm().transpose();
    if (!widths.allFinite() || (widths.array() <= T{0}).any()) {
      return nullptr;
    }
    axes.array().rowwise() /= widths.transpose().array();
    constexpr T tolerance = T{8} * std::numeric_limits<T>::epsilon();
    const Matrix gram = axes.transpose() * axes;
    if ((gram - Matrix::Identity()).cwiseAbs().maxCoeff() > tolerance) {
      return nullptr;
    }
    Box<T, Dim> box;
    box.col(0).setZero();
    box.col(1) = widths;
    return cache(axes.transpose(), box, two_cosets);
  };

  if (cell.orthogonal()) {
    if (const auto *candidate = cache_rectangular(matrix, false)) {
      return candidate;
    }
  }
  for (Eigen::Index i = 0; i < Dim; ++i) {
    for (Eigen::Index j = i + 1; j < Dim; ++j) {
      Matrix axes;
      axes.col(0) = matrix.col(i) + matrix.col(j);
      axes.col(1) = matrix.col(i) - matrix.col(j);
      if constexpr (Dim == 3) {
        axes.col(2) = matrix.col(3 - i - j);
      }
      if (const auto *candidate = cache_rectangular(axes, true)) {
        return candidate;
      }
    }
  }
  return cache(Matrix::Identity(), std::nullopt, false);
}

template <typename T, size_t Dim>
auto k_nearest_periodic_cell_impl(const typename KDNode<T, Dim>::Type &query,
                                 const PeriodicCell<T, Dim> &cell,
                                 const PeriodicCellTree<T, Dim> *cached, size_t k) {
  using Vector = typename KDNode<T, Dim>::Type;
  using Buffer = typename BufferTrait<T, Dim>::Type;
  Buffer result;
  if (!cached) {
    return result;
  }

  const Vector centered = cell.center(query);
  if (!centered.allFinite()) {
    throw std::overflow_error("Periodic cell query coordinates are too large");
  }
  if (cached->box) {
    return cached->search_rectangular(centered, k);
  }

  const auto &tree = cached->tree;
  const auto search = [&](const Vector &image) {
    Buffer neighbors;
    neighbors.emplace_back(tree, (tree->point - image).squaredNorm());
    k_nearest_impl<T, Dim>(tree, image, 0, k, neighbors);
    return neighbors;
  };
  const auto initial = search(centered);
  // The initial k distinct nodes bound the final kth distance from above.
  const T radius_sq = initial.back().second;
  std::unordered_map<typename KDNode<T, Dim>::Ptr, T> best(initial.begin(), initial.end());
  cell.visit_images(
      centered, tree->lower, tree->upper, std::sqrt(radius_sq), [&](const Vector &image) {
        const Vector outside = (tree->lower - image).cwiseMax(image - tree->upper).cwiseMax(T{0});
        if (outside.squaredNorm() > radius_sq) {
          return;
        }
        // A node outside an image's top k already has k other nodes
        // at least as close, even after taking periodic minima.
        for (const auto &[node, distance] : search(image)) {
          if (distance <= radius_sq) {
            auto [position, inserted] = best.try_emplace(node, distance);
            if (!inserted) {
              position->second = std::min(position->second, distance);
            }
          }
        }
      });

  result.assign(best.begin(), best.end());
  result.sort([](const auto &a, const auto &b) { return a.second < b.second; });
  while (result.size() > k) {
    result.pop_back();
  }
  return result;
}
} // namespace arbol_kd

#endif // ARBOL_KD_SEARCH_PERIODIC_CELL_HH
