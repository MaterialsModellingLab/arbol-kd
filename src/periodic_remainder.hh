/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_PERIODIC_REMAINDER_HH
#define ARBOL_KD_PERIODIC_REMAINDER_HH

#include <cmath>

namespace arbol_kd {
template <typename T>
T nearest_periodic_remainder(T delta, T period) {
  const T remainder = std::remainder(delta, period);
  // Keep the half-period image selected by rounding the shift away from zero.
  if (T{2} * std::abs(remainder) == period) {
    return -std::copysign(std::abs(remainder), delta);
  }
  return remainder;
}

template <typename T>
T nearest_periodic_remainder(T point, T origin, T period) {
  const T delta = point - origin;
  if (!std::isfinite(delta)) {
    return nearest_periodic_remainder(
        std::remainder(point, period) - std::remainder(origin, period), period);
  }

  // Recover the rounding error of point - origin before reducing modulo the period.
  const T recovered_origin = point - delta;
  const T error = (point - (delta + recovered_origin)) + (recovered_origin - origin);
  if (error == T{0}) {
    return nearest_periodic_remainder(delta, period);
  }
  const T remainder =
      std::remainder(std::remainder(delta, period) + std::remainder(error, period), period);
  return T{2} * std::abs(remainder) == period
             ? -std::copysign(std::abs(remainder), delta)
             : remainder;
}

template <typename T>
T wrap_periodic_coordinate(T point, T origin, T end, T step) {
  if (step > T{0} ? origin <= point && point < end : end < point && point <= origin) {
    return point;
  }
  if (point == end) {
    return origin;
  }
  T offset = nearest_periodic_remainder(point, origin, std::abs(step));
  if (offset != T{0} && std::signbit(offset) != std::signbit(step)) {
    offset += step;
  }
  const T wrapped = origin + offset;
  const bool crosses_end = step > T{0} ? wrapped >= end : wrapped <= end;
  return crosses_end ? origin : wrapped;
}
} // namespace arbol_kd

#endif // ARBOL_KD_PERIODIC_REMAINDER_HH
