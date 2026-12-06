/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_SEARCH_PERIODIC_HH
#define ARBOL_KD_SEARCH_PERIODIC_HH

#include "kd_node.hh"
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
inline typename KDNode<T, Dim>::Type img_dist_impl(const typename KDNode<T, Dim>::Type &p1,
                                                   const typename KDNode<T, Dim>::Type &p2,
                                                   const Box<T, Dim> &box) {
  const auto &delta = p1 - p2;
  const auto &box_len = box.col(1) - box.col(0);
  return delta - (((delta).array() / box_len.array()).round().array() * box_len.array()).matrix();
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

  const auto &box_min = box.col(0);
  const auto &box_len = box.col(1) - box.col(0);
  const auto &mapped =
      point.array() -
      (((point - box_min).array() / box_len.array()).array().floor().array() * box_len.array())
          .array();
  return mapped;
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
inline typename KDNode<T, Dim>::Type clamp2nearest_impl(const typename KDNode<T, Dim>::Type &point,
                                                        const typename KDNode<T, Dim>::Type &query,
                                                        const Box<T, Dim> &box) {
  const auto &delta = img_dist_impl<T, Dim>(point, query, box);
  return query + delta;
}

template <typename T, size_t Dim>
inline T periodic_subtree_distance_sq(const KDNode<T, Dim> *node,
                                      const typename KDNode<T, Dim>::Type &query,
                                      const typename KDNode<T, Dim>::Type &box_len) {
  if (!node) {
    return std::numeric_limits<T>::infinity();
  }

  // The nearest image of the interval center gives the nearest image of the
  // interval itself. Intervals spanning a full period have zero lower bound.
  const auto half_width = ((node->upper - node->lower) * T{0.5}).eval();
  const auto delta = (node->lower + half_width - query).eval();
  const auto wrapped = delta.array() - (delta.array() / box_len.array()).round() * box_len.array();
  return (wrapped.abs() - half_width.array()).max(T{0}).matrix().squaredNorm();
}

template <typename T, size_t Dim>
void search_periodic_subtree(const typename KDNode<T, Dim>::Ptr &node,
                             const typename KDNode<T, Dim>::Type &query, const Box<T, Dim> &box,
                             const typename KDNode<T, Dim>::Type &box_len, size_t k,
                             typename BufferTrait<T, Dim>::Type &buf) {
  const auto distance_sq = img_dist_impl<T, Dim>(node->point, query, box).squaredNorm();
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
  auto near_distance = periodic_subtree_distance_sq<T, Dim>(near_child->get(), query, box_len);
  auto far_distance = periodic_subtree_distance_sq<T, Dim>(far_child->get(), query, box_len);
  if (far_distance < near_distance) {
    std::swap(near_child, far_child);
    std::swap(near_distance, far_distance);
  }
  if (*near_child && (buf.size() < k || near_distance <= buf.back().second)) {
    search_periodic_subtree<T, Dim>(*near_child, query, box, box_len, k, buf);
  }
  if (*far_child && (buf.size() < k || far_distance <= buf.back().second)) {
    search_periodic_subtree<T, Dim>(*far_child, query, box, box_len, k, buf);
  }
}

template <typename T, size_t Dim>
inline auto k_nearest_periodic_impl(const typename KDNode<T, Dim>::Ptr &tree,
                                    const typename KDNode<T, Dim>::Type &query,
                                    const Box<T, Dim> &box, size_t k) {
  typename BufferTrait<T, Dim>::Type buf;
  if (tree && k != 0) {
    const typename KDNode<T, Dim>::Type box_len = box.col(1) - box.col(0);
    search_periodic_subtree<T, Dim>(tree, query, box, box_len, k, buf);
  }
  return buf;
}
} // namespace arbol_kd

#endif // ARBOL_KD_SEARCH_PERIODIC_HH