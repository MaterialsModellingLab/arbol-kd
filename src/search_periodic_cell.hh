/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_SEARCH_PERIODIC_CELL_HH
#define ARBOL_KD_SEARCH_PERIODIC_CELL_HH

#include "kd_node.hh"
#include "periodic_cell.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/QR>

namespace arbol_kd {
template <typename T, size_t Dim>
class NearestPeriodicCell {
public:
  using Vector = typename KDNode<T, Dim>::Type;
  using Matrix = Eigen::Matrix<T, Dim, Dim>;

  explicit NearestPeriodicCell(const Matrix &cell) : original_(cell) {
    const Matrix reduced = reduce_basis(cell);
    basis_reduced_ = reduced != cell;
    const Vector widths = reduced.colwise().stableNorm().transpose();
    const Matrix axes = reduced.array().rowwise() / widths.transpose().array();
    const Matrix gram = axes.transpose() * axes;
    orthogonal_ = (gram - gram.diagonal().asDiagonal().toDenseMatrix()).isZero(T{0});
    if (orthogonal_) {
      ordered_cell_ = reduced;
      search_inverse_ =
          basis_reduced_ ? periodic_cell_detail::cell_inverse(reduced) : original_.inverse();
      if (const auto steps = periodic_cell_detail::axis_steps(reduced)) {
        axis_periods_ = steps->cwiseAbs();
      }
      return;
    }

    // Start the enumeration with the longest basis vectors so a tight
    // distance bound can eliminate branches before visiting the short axes.
    std::array<Eigen::Index, Dim> order;
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      order[axis] = axis;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&widths](auto a, auto b) { return widths[a] < widths[b]; });
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      ordered_cell_.col(axis) = reduced.col(order[axis]);
    }
    search_inverse_ = periodic_cell_detail::cell_inverse(ordered_cell_);
    const auto qr = ordered_cell_.householderQr();
    to_search_axes_ = qr.householderQ().transpose();
    triangular_ = qr.matrixQR().template triangularView<Eigen::Upper>();
  }

  Vector nearest_displacement(const Vector &point, const Vector &query) const {
    if (axis_periods_) {
      Vector displacement;
      for (Eigen::Index axis = 0; axis < Dim; ++axis) {
        displacement[axis] = nearest_periodic_remainder(point[axis], query[axis], (*axis_periods_)[axis]);
      }
      return displacement;
    }
    const Vector delta = point - query;
    if (!delta.allFinite()) {
      return nearest_delta(center(point) - center(query));
    }

    // Recover the low bits lost by subtracting coordinates of different
    // magnitudes before reducing the displacement modulo the lattice.
    const Vector recovered_query = point - delta;
    const Vector error = (point - (delta + recovered_query)) + (recovered_query - query);
    const Vector centered = center(delta);
    return nearest_delta(error.isZero(T{0}) ? centered : center(centered + center(error)));
  }

private:
  Vector center(const Vector &delta) const {
    // Use the supplied basis for the initial translation. Small rounding
    // errors in a reduced basis would be amplified by a large image index.
    const Vector local = basis_reduced_ ? original_.center(delta) : delta;
    const Vector index = (search_inverse_ * local).array().round().matrix();
    return periodic_cell_detail::subtract_shift(local, ordered_cell_, index);
  }

  Vector nearest_delta(const Vector &centered) const {
    if (!centered.allFinite()) {
      throw std::overflow_error("Periodic cell displacement is too large");
    }
    if (orthogonal_) {
      return centered;
    }

    // In QR coordinates, each row depends only on its own lattice index
    // and the indices to its right. Enumerate within the initial radius.
    const Vector projected = to_search_axes_ * centered;
    Vector best = centered;
    T distance = best.stableNorm();
    const T radius = distance;
    Vector index = Vector::Zero();
    const auto enumerate = [&](auto &self, Eigen::Index axis, T remaining) -> void {
      if (axis < 0) {
        const Vector image = periodic_cell_detail::subtract_shift(centered, ordered_cell_, index);
        const T candidate = image.stableNorm();
        if (candidate < distance) {
          distance = candidate;
          best = image;
        }
        return;
      }

      const auto row = triangular_.row(axis).tail(Dim - axis - 1);
      const auto tail = index.tail(Dim - axis - 1);
      const T target = projected[axis] - row.dot(tail);
      constexpr T rounding_slack = T{32} * std::numeric_limits<T>::epsilon();
      const T padding = rounding_slack *
                        (std::abs(projected[axis]) + row.cwiseAbs().dot(tail.cwiseAbs()));
      remaining += padding + rounding_slack * radius;
      const T diagonal = triangular_(axis, axis);
      // The first index changes only this coordinate, so only the nearest
      // integer (or either integer at a tie) can improve the distance.
      const T reach = axis == 0
                          ? std::min(remaining, std::abs(diagonal) * T{0.5} + padding)
                          : remaining;
      const T a = (target - reach) / diagonal;
      const T b = (target + reach) / diagonal;
      const T first = std::ceil(std::min(a, b));
      const T last = std::floor(std::max(a, b));
      constexpr T max_index = T{1} / std::numeric_limits<T>::epsilon();
      if (!std::isfinite(first) || !std::isfinite(last) || std::abs(first) > max_index ||
          std::abs(last) > max_index) {
        throw std::overflow_error("Periodic cell image range is too large");
      }

      for (auto n = static_cast<std::int64_t>(first); n <= static_cast<std::int64_t>(last); ++n) {
        index[axis] = static_cast<T>(n);
        const T gap = std::abs(diagonal * index[axis] - target);
        if (gap <= remaining) {
          const T ratio = remaining > T{0} ? gap / remaining : T{0};
          self(self, axis - 1, remaining * std::sqrt((T{1} - ratio) * (T{1} + ratio)));
        }
      }
    };
    enumerate(enumerate, Dim - 1, radius);
    return best;
  }

  static Matrix reduce_basis(Matrix basis) {
    // Integer column subtractions preserve the lattice. Skip half-integer
    // ties unless a subtraction also yields a meaningful decrease in length.
    constexpr T min_decrease = T{8} * std::numeric_limits<T>::epsilon();
    for (int pass = 0; pass < 32; ++pass) {
      bool shortened = false;
      for (Eigen::Index i = 0; i < Dim; ++i) {
        const auto accept_reduction = [&](const Vector &candidate, bool size_reduced) {
          const T candidate_length = candidate.stableNorm();
          const T current_length = basis.col(i).stableNorm();
          // Removing a component along a very short column may leave the
          // rounded norm unchanged, even when the projection decreases.
          if (candidate_length > T{0} &&
              (candidate_length < current_length * (T{1} - min_decrease) ||
               (size_reduced && candidate_length == current_length))) {
            basis.col(i) = candidate;
            shortened = true;
          }
        };
        for (Eigen::Index j = 0; j < Dim; ++j) {
          if (i == j) {
            continue;
          }
          const T length = basis.col(j).stableNorm();
          const Vector axis = basis.col(j) / length;
          const T projection = axis.dot(basis.col(i) / length);
          const T multiple = std::round(projection);
          if (!std::isfinite(multiple) || multiple == T{0}) {
            continue;
          }
          Vector candidate;
          for (Eigen::Index row = 0; row < Dim; ++row) {
            candidate[row] = std::fma(-multiple, basis(row, j), basis(row, i));
          }
          accept_reduction(candidate, std::abs(projection) > T{0.5} + min_decrease);
        }
        if constexpr (Dim == 3) {
          // A vector can be shortened by two columns together even when
          // neither column alone shortens it.
          const Vector first = basis.col((i + 1) % Dim);
          const Vector second = basis.col((i + 2) % Dim);
          for (const T sign : {T{-1}, T{1}}) {
            const Vector combination = first + sign * second;
            accept_reduction(basis.col(i) + combination, false);
            accept_reduction(basis.col(i) - combination, false);
          }
        }
      }
      if (!shortened) {
        break;
      }
    }
    return basis;
  }

  PeriodicCell<T, Dim> original_;
  Matrix ordered_cell_;
  Matrix search_inverse_;
  Matrix to_search_axes_;
  Matrix triangular_;
  std::optional<Vector> axis_periods_;
  bool orthogonal_;
  bool basis_reduced_;
};

template <typename T, size_t Dim>
auto k_nearest_periodic_cell_impl(const KDNode<T, Dim> *tree,
                                 const typename KDNode<T, Dim>::Type &query,
                                 const NearestPeriodicCell<T, Dim> &cell, size_t k) {
  using Node = KDNode<T, Dim>;
  std::vector<std::pair<const Node *, T>> neighbors;
  if (!tree || k == 0) {
    return neighbors;
  }

  const auto collect = [&](auto &self, const Node *node) -> void {
    if (node) {
      const T distance = cell.nearest_displacement(node->point, query).stableNorm();
      neighbors.emplace_back(node, distance);
      self(self, node->left.get());
      self(self, node->right.get());
    }
  };
  collect(collect, tree);

  const auto count = std::min(k, neighbors.size());
  std::partial_sort(neighbors.begin(), neighbors.begin() + count, neighbors.end(),
                    [](const auto &a, const auto &b) { return a.second < b.second; });
  neighbors.resize(count);
  return neighbors;
}
} // namespace arbol_kd

#endif // ARBOL_KD_SEARCH_PERIODIC_CELL_HH
