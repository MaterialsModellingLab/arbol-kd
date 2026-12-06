# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

class KDNode2D:
    def __init__(self) -> None: ...
    def __repr__(self, max_depth: int = 3) -> str: ...

class KDNode3D:
    def __init__(self) -> None: ...
    def __repr__(self, max_depth: int = 3) -> str: ...

def build_tree_2d(points: ArrayLike) -> KDNode2D | None: ...
def build_tree_3d(points: ArrayLike) -> KDNode3D | None: ...
def k_nearest(
    tree: KDNode2D | KDNode3D | None, query: ArrayLike, k: int
) -> NDArray[np.float64]: ...
def v_k_nearest(
    tree: KDNode2D | KDNode3D | None, queries: ArrayLike, k: int
) -> list[NDArray[np.float64]]: ...
def k_nearest_periodic(
    tree: KDNode2D | KDNode3D | None,
    query: ArrayLike,
    box: ArrayLike,
    k: int,
) -> NDArray[np.float64]: ...
def v_k_nearest_periodic(
    tree: KDNode2D | KDNode3D | None,
    queries: ArrayLike,
    box: ArrayLike,
    k: int,
) -> list[NDArray[np.float64]]: ...
def clamp2periodic_box(
    points: ArrayLike, box: ArrayLike
) -> NDArray[np.float64]: ...
def clamp2nearest(
    points: ArrayLike, query: ArrayLike, box: ArrayLike
) -> NDArray[np.float64]: ...
def v_clamp2nearest(
    points_list: Sequence[ArrayLike], query: ArrayLike, box: ArrayLike
) -> list[NDArray[np.float64]]: ...
