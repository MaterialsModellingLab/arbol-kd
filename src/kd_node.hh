/*
 * Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ARBOL_KD_KD_NODE_HH
#define ARBOL_KD_KD_NODE_HH

#include <cstddef>

#include <Eigen/Core>
#include <memory>

namespace arbol_kd {
template <typename T, std::size_t Dim>
struct PeriodicCellTree;

template <typename T, std::size_t Dim>
struct KDNode {
  using Ptr = std::shared_ptr<KDNode>;
  using Type = Eigen::Vector<T, Dim>;
  Type point = Type::Zero();
  Type lower = Type::Zero();
  Type upper = Type::Zero();
  KDNode::Ptr left, right;
  // Transformed nodes refer to their originals in the tree that owns the cache.
  const KDNode *source = nullptr;
  mutable std::shared_ptr<const PeriodicCellTree<T, Dim>> periodic_cell;
};
} // namespace arbol_kd

#endif // ARBOL_KD_KD_POINT_HH
