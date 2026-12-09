/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_PERIODIC_CELL_HH
#define ARBOL_KD_PERIODIC_CELL_HH

#include "periodic_remainder.hh"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include <Eigen/LU>

namespace arbol_kd {
namespace periodic_cell_detail {
template <typename T, int Dim>
std::optional<Eigen::Vector<T, Dim>> axis_steps(const Eigen::Matrix<T, Dim, Dim> &basis) {
  if (((basis.array() != T{0}).rowwise().count() == 1).all()) {
    return Eigen::Vector<T, Dim>(basis.rowwise().sum());
  }
  return std::nullopt;
}

template <typename T, int Dim>
Eigen::Vector<T, Dim> subtract_shift(Eigen::Vector<T, Dim> displacement,
                                    const Eigen::Matrix<T, Dim, Dim> &basis,
                                    const Eigen::Vector<T, Dim> &index) {
  // Keep the small residual when products in the lattice shift are much
  // larger than the wrapped displacement.
  for (Eigen::Index row = 0; row < Dim; ++row) {
    T sum = displacement[row];
    T correction = T{0};
    for (Eigen::Index col = 0; col < Dim; ++col) {
      const T product = -basis(row, col) * index[col];
      const T next = sum + product;
      const T recovered_product = next - sum;
      const T addition_error = (sum - (next - recovered_product)) + (product - recovered_product);
      correction += addition_error + std::fma(-basis(row, col), index[col], -product);
      sum = next;
    }
    displacement[row] = sum + correction;
  }
  return displacement;
}

template <typename T, int Dim>
Eigen::Matrix<T, Dim, Dim> cell_inverse(const Eigen::Matrix<T, Dim, Dim> &matrix) {
  // Check rank after removing differences in basis vector lengths.
  const Eigen::Vector<T, Dim> scales = matrix.cwiseAbs().colwise().maxCoeff().transpose();
  if ((scales.array() == T{0}).any()) {
    throw std::invalid_argument("Periodic cell vectors must be linearly independent");
  }
  const Eigen::Matrix<T, Dim, Dim> scaled = matrix.array().rowwise() / scales.transpose().array();
  const auto lu = scaled.fullPivLu();
  if (!lu.isInvertible()) {
    throw std::invalid_argument("Periodic cell vectors must be linearly independent");
  }
  Eigen::Matrix<T, Dim, Dim> inverse = lu.inverse();
  inverse.array().colwise() /= scales.array();
  if (!inverse.allFinite()) {
    throw std::invalid_argument("Periodic cell inverse is too large");
  }
  return inverse;
}
} // namespace periodic_cell_detail

template <typename T, int Dim>
class PeriodicCell {
public:
  using Vector = Eigen::Vector<T, Dim>;
  using Matrix = Eigen::Matrix<T, Dim, Dim>;

  explicit PeriodicCell(const Matrix &cell) : cell_(cell) {
    if (!cell_.allFinite()) {
      throw std::invalid_argument("Periodic cell vectors must be finite");
    }
    inverse_ = periodic_cell_detail::cell_inverse(cell_);
    wrap_axis_steps_ = periodic_cell_detail::axis_steps(cell_);
  }

  const Matrix &inverse() const { return inverse_; }

  Vector center(const Vector &delta) const {
    const Vector index = (inverse_ * delta).array().round().matrix();
    return periodic_cell_detail::subtract_shift(delta, cell_, index);
  }

  Vector wrap(const Vector &point, const Vector &origin) const {
    if (wrap_axis_steps_) {
      Vector wrapped;
      for (Eigen::Index axis = 0; axis < Dim; ++axis) {
        const T step = (*wrap_axis_steps_)[axis];
        wrapped[axis] = wrap_periodic_coordinate(point[axis], origin[axis], origin[axis] + step, step);
      }
      return wrapped;
    }
    const Vector delta = point - origin;
    const Vector fractional = inverse_ * delta;
    const Vector fractional_tolerance = T{Dim} * std::numeric_limits<T>::epsilon() *
                                        (inverse_.cwiseAbs() * delta.cwiseAbs());
    if ((fractional.array() >= T{0}).all() &&
        (fractional.array() < T{1} - fractional_tolerance.array()).all()) {
      return point;
    }
    // Recompute fractional coordinates near zero so a lattice translation
    // does not turn a point on a lower face into a point on the upper face.
    const Vector index = fractional.array().round().matrix();
    const Vector residual = periodic_cell_detail::subtract_shift(delta, cell_, index);
    const Vector remainder = inverse_ * residual;
    const Vector tolerance = T{Dim} * std::numeric_limits<T>::epsilon() *
                             (inverse_.cwiseAbs() * residual.cwiseAbs());
    Vector wrapped = (remainder.array() - remainder.array().floor()).matrix();
    for (Eigen::Index axis = 0; axis < Dim; ++axis) {
      if (std::abs(remainder[axis]) <= tolerance[axis] || wrapped[axis] == T{1}) {
        wrapped[axis] = T{0};
      }
    }
    return origin + cell_ * wrapped;
  }

private:
  Matrix cell_;
  Matrix inverse_;
  std::optional<Vector> wrap_axis_steps_;
};
} // namespace arbol_kd

#endif // ARBOL_KD_PERIODIC_CELL_HH
