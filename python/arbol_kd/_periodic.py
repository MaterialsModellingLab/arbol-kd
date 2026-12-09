# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import arbol_kd as _native
from .arbol_kd import KDNode2D, KDNode3D


def _check_periodic_arguments(box: ArrayLike | None, cell: ArrayLike | None) -> None:
    if (box is None) == (cell is None):
        raise TypeError("Specify exactly one of 'box' or 'cell'.")


def _cell_matrix(cell: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(cell, dtype=np.float64)
    if matrix.shape not in ((2, 2), (3, 3)):
        raise ValueError("Expected cell shape (2, 2) or (3, 3)")
    return matrix


def _point_rows(points: ArrayLike, dimension: int) -> NDArray[np.float64]:
    rows = np.asarray(points, dtype=np.float64)
    if rows.shape == (0,):
        return rows.reshape(0, dimension)
    if rows.ndim != 2 or rows.shape[1] != dimension:
        raise ValueError(f"Expected shape (N, {dimension})")
    return rows


def k_nearest_periodic(
    tree: KDNode2D | KDNode3D | None,
    query: ArrayLike,
    box: ArrayLike | None = None,
    k: int | None = None,
    *,
    cell: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Return stored points ordered by their nearest periodic image distance."""
    _check_periodic_arguments(box, cell)
    if k is None:
        raise TypeError("Missing required argument 'k'.")
    if cell is not None:
        return _native._k_nearest_cell(tree, query, _cell_matrix(cell), k)
    assert box is not None
    return _native.k_nearest_periodic(tree, query, box, k)


def v_k_nearest_periodic(
    tree: KDNode2D | KDNode3D | None,
    queries: ArrayLike,
    box: ArrayLike | None = None,
    k: int | None = None,
    *,
    cell: ArrayLike | None = None,
) -> list[NDArray[np.float64]]:
    """Run a periodic nearest-neighbor search for each query."""
    _check_periodic_arguments(box, cell)
    if k is None:
        raise TypeError("Missing required argument 'k'.")
    if cell is not None:
        matrix = _cell_matrix(cell)
        return _native._v_k_nearest_cell(
            tree, _point_rows(queries, matrix.shape[0]), matrix, k
        )
    assert box is not None
    return _native.v_k_nearest_periodic(tree, queries, box, k)


def clamp2nearest(
    points: ArrayLike,
    query: ArrayLike,
    box: ArrayLike | None = None,
    *,
    cell: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Return the Euclidean-nearest periodic image of each point to query."""
    _check_periodic_arguments(box, cell)
    if cell is not None:
        matrix = _cell_matrix(cell)
        return _native._clamp2nearest_cell(
            _point_rows(points, matrix.shape[0]), query, matrix
        )
    assert box is not None
    return _native.clamp2nearest(points, query, box)


def v_clamp2nearest(
    points_list: Sequence[ArrayLike],
    query: ArrayLike,
    box: ArrayLike | None = None,
    *,
    cell: ArrayLike | None = None,
) -> list[NDArray[np.float64]]:
    """Apply nearest-image clamping to each batch of points."""
    _check_periodic_arguments(box, cell)
    if cell is not None:
        matrix = _cell_matrix(cell)
        batches = [_point_rows(points, matrix.shape[0]) for points in points_list]
        return _native._v_clamp2nearest_cell(batches, query, matrix)
    assert box is not None
    return _native.v_clamp2nearest(points_list, query, box)


def clamp2periodic_cell(
    points: ArrayLike,
    *,
    cell: ArrayLike,
    origin: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Wrap points into the cell with fractional coordinates in [0, 1)."""
    matrix = _cell_matrix(cell)
    dimension = matrix.shape[0]
    if origin is None:
        origin = np.zeros(dimension)
    return _native._clamp2periodic_cell(_point_rows(points, dimension), matrix, origin)
