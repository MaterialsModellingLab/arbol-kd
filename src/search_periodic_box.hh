/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_SEARCH_PERIODIC_BOX_HH
#define ARBOL_KD_SEARCH_PERIODIC_BOX_HH

#include "kd_node.hh"
#include "periodic_remainder.hh"
#include "trait.hh"

#include <algorithm>
#include <limits>

#include <Eigen/Core>

namespace arbol_kd {
template <typename T, size_t Dim>
using Box = Eigen::Matrix<T, Dim, 2>;

/**
 * @brief Calculate the image distance between two points in a periodic box.
 *
 * @tparam T Type of the point coordinates (e.g., float, double)
 * @tparam Dim Dimension of the point (e.g., 2D, 3D)
 * @param p1 A point in the periodic space
 * @param p2 Another point in the periodic space
 * @param box Periodic box defined by two corners (min and max)
 * @return KDNode<T, Dim>::Type The image distance vector between p1 and p2
 */
template <typename T, size_t Dim>
inline typename KDNode<T, Dim>::Type
periodic_box_displacement(const typename KDNode<T, Dim>::Type &p1,
                          const typename KDNode<T, Dim>::Type &p2,
                          const Box<T, Dim> &box) {
  typename KDNode<T, Dim>::Type delta;
  for (Eigen::Index axis = 0; axis < Dim; ++axis) {
    delta[axis] = nearest_periodic_remainder(p1[axis], p2[axis], box(axis, 1) - box(axis, 0));
  }
  return delta;
}

/**
 * @brief Clamp a point to the periodic image within a box.
 *
 * @tparam T Type of the point coordinates (e.g., float, double)
 * @tparam Dim Dimension of the point (e.g., 2D, 3D)
 * @param point point to be clamped
 * @param box periodic box defined by two corners (min and max)
 * @return KDNode<T, Dim>::Type clamped point
 */
template <typename T, size_t Dim>
inline typename KDNode<T, Dim>::Type
clamp2periodic_box_impl(const typename KDNode<T, Dim>::Type &point, const Box<T, Dim> &box) {
  typename KDNode<T, Dim>::Type wrapped;
  for (Eigen::Index axis = 0; axis < Dim; ++axis) {
    const T lower = box(axis, 0);
    const T upper = box(axis, 1);
    wrapped[axis] = wrap_periodic_coordinate(point[axis], lower, upper, upper - lower);
  }
  return wrapped;
}

/**
 * @brief Clamp a point to the nearest periodic "image" relative to a query point.
 *
 * @tparam T Type of the point coordinates (e.g., float, double)
 * @tparam Dim Dimension of the point (e.g., 2D, 3D)
 * @param point point to be clamped
 * @param query query point to which the clamping is relative
 * @param box periodic box defined by two corners (min and max)
 * @return KDNode<T, Dim>::Type clamped point
 */
template <typename T, size_t Dim>
inline typename KDNode<T, Dim>::Type
clamp2nearest_box_impl(const typename KDNode<T, Dim>::Type &point,
                       const typename KDNode<T, Dim>::Type &query,
                       const Box<T, Dim> &box) {
  const auto delta = periodic_box_displacement<T, Dim>(point, query, box);
  return ((point - query).array() == delta.array()).select(point, query + delta);
}

template <typename T, size_t Dim>
inline T periodic_box_subtree_distance_sq(const KDNode<T, Dim> *node,
                                          const typename KDNode<T, Dim>::Type &query,
                                          const typename KDNode<T, Dim>::Type &box_len) {
  if (!node) {
    return std::numeric_limits<T>::infinity();
  }

  // Measure from the lower endpoint so constructing a large absolute
  // midpoint cannot round away a small interval width.
  typename KDNode<T, Dim>::Type outside;
  for (Eigen::Index axis = 0; axis < Dim; ++axis) {
    const T period = box_len[axis];
    const T width = node->upper[axis] - node->lower[axis];
    const T offset = nearest_periodic_remainder(query[axis], node->lower[axis], period);
    const T distance = offset >= T{0} ? offset - width
                                     : std::min(-offset, (period - width) + offset);
    outside[axis] = std::max(T{0}, distance);
  }
  return outside.squaredNorm();
}

template <typename T, size_t Dim>
void search_periodic_box_subtree(const typename KDNode<T, Dim>::Ptr &node,
                                 const typename KDNode<T, Dim>::Type &query, const Box<T, Dim> &box,
                                 const typename KDNode<T, Dim>::Type &box_len, size_t k,
                                 typename BufferTrait<T, Dim>::Type &buf) {
  const auto distance_sq = periodic_box_displacement<T, Dim>(node->point, query, box).squaredNorm();
  if (buf.size() < k || distance_sq < buf.back().second) {
    const auto position =
        std::upper_bound(buf.begin(), buf.end(), distance_sq,
                         [](T distance, const auto &entry) { return distance < entry.second; });
    buf.emplace(position, node, distance_sq);
    if (buf.size() > k) {
      buf.pop_back();
    }
  }

  auto near_child = &node->left;
  auto far_child = &node->right;
  auto near_distance = periodic_box_subtree_distance_sq<T, Dim>(near_child->get(), query, box_len);
  auto far_distance = periodic_box_subtree_distance_sq<T, Dim>(far_child->get(), query, box_len);
  if (far_distance < near_distance) {
    std::swap(near_child, far_child);
    std::swap(near_distance, far_distance);
  }
  if (*near_child && (buf.size() < k || near_distance <= buf.back().second)) {
    search_periodic_box_subtree<T, Dim>(*near_child, query, box, box_len, k, buf);
  }
  if (*far_child && (buf.size() < k || far_distance <= buf.back().second)) {
    search_periodic_box_subtree<T, Dim>(*far_child, query, box, box_len, k, buf);
  }
}

template <typename T, size_t Dim>
inline auto k_nearest_periodic_box_impl(const typename KDNode<T, Dim>::Ptr &tree,
                                        const typename KDNode<T, Dim>::Type &query,
                                        const Box<T, Dim> &box, size_t k) {
  typename BufferTrait<T, Dim>::Type buf;
  if (tree && k != 0) {
    const typename KDNode<T, Dim>::Type box_len = box.col(1) - box.col(0);
    search_periodic_box_subtree<T, Dim>(tree, query, box, box_len, k, buf);
  }
  return buf;
}
} // namespace arbol_kd

#endif // ARBOL_KD_SEARCH_PERIODIC_BOX_HH
