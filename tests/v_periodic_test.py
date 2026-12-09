# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

from itertools import product

import arbol_kd as akd
import numpy as np
import pytest


def test_v_k_nearest_periodic_2d():
    """
    Test the k-nearest neighbors search in a 2D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    box = np.array([[0.0, 2.1], [0.0, 2.1]])
    tree = akd.build_tree_2d(points)

    # Query for the k-nearest neighbors of a point
    queries = np.array([[1.2, 1.2], [1.6, 1.6]])
    k = 3
    actual = akd.v_k_nearest_periodic(tree, queries, box, k)

    # Check if the nearest neighbors are correct
    expect = [
        np.array([[1.0, 1.0], [3.0, 3.0], [2.0, 2.0]]),
        np.array([[2.0, 2.0], [0.0, 0.0], [1.0, 1.0]]),
    ]
    assert np.allclose(expect, actual), f"Expected {expect}, got {actual}"


def test_v_clamp2nearest_2d():
    """
    Test the clamping of nearest neighbor search in a 2D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points1 = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    points2 = np.array([[0.9, 0.9], [1.1, 1.1], [2.1, 2.1], [3.1, 3.1]])
    points_list = [points1, points2]
    box = np.array([[0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    query = np.array([2.0, 2.0])
    actual = akd.v_clamp2nearest(points_list, query, box)

    # Check if the nearest neighbor is clamped correctly
    expect = [
        [[2.1, 2.1], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        [[3.0, 3.0], [1.1, 1.1], [2.1, 2.1], [1.0, 1.0]],
    ]
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_v_k_nearest_periodic_3d():
    """
    Test the k-nearest neighbors search in a 3D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    )
    box = np.array([[0.0, 2.1], [0.0, 2.1], [0.0, 2.1]])
    tree = akd.build_tree_3d(points)

    # Query for the k-nearest neighbors of a point
    queries = np.array([[1.2, 1.2, 1.2], [1.6, 1.6, 1.6]])
    k = 3
    actual = akd.v_k_nearest_periodic(tree, queries, box, k)

    # Check if the nearest neighbors are correct
    expect = [
        np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0], [2.0, 2.0, 2.0]]),
        np.array([[2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
    ]
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_v_clamp2nearest_3d():
    """
    Test the clamping of nearest neighbor search in a 3D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points1 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    )
    points2 = np.array(
        [[0.9, 0.9, 0.9], [1.1, 1.1, 1.1], [2.1, 2.1, 2.1], [3.1, 3.1, 3.1]]
    )
    points_list = [points1, points2]
    box = np.array([[0.0, 2.1], [0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    query = np.array([2.0, 2.0, 2.0])
    actual = akd.v_clamp2nearest(points_list, query, box)

    # Check if the nearest neighbor is clamped correctly
    expect = [
        [[2.1, 2.1, 2.1], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]],
        [[3.0, 3.0, 3.0], [1.1, 1.1, 1.1], [2.1, 2.1, 2.1], [1.0, 1.0, 1.0]],
    ]
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


@pytest.mark.parametrize(
    ("build_tree", "cell"),
    [
        (akd.build_tree_2d, np.array([[1, 8], [0, 1]])),
        (
            akd.build_tree_3d,
            np.array([[1, -0.5, 0], [0, np.sqrt(3) / 2, 0], [0, 0, 1.6]]),
        ),
    ],
)
def test_batched_cell_neighbors_and_clamping_match_single_queries(build_tree, cell):
    rng = np.random.default_rng(850)
    dimension = len(cell)
    points = rng.random((24, dimension)) @ cell.T
    queries = rng.random((4, dimension)) @ cell.T
    queries[1] += cell @ np.arange(8, 8 + dimension)
    points[0] -= cell @ np.arange(4, 4 + dimension)
    tree = build_tree(points)

    for query, neighbors in zip(
        queries, akd.v_k_nearest_periodic(tree, queries, k=8, cell=cell), strict=True
    ):
        np.testing.assert_array_equal(
            neighbors, akd.k_nearest_periodic(tree, query, k=8, cell=cell)
        )
        for points_batch, images in zip(
            [points[:6], points[6:]],
            akd.v_clamp2nearest([points[:6], points[6:]], query, cell=cell),
            strict=True,
        ):
            np.testing.assert_allclose(
                images, akd.clamp2nearest(points_batch, query, cell=cell), atol=1e-12
            )


@pytest.mark.parametrize("geometry", [{}, {"box": "invalid", "cell": "invalid"}])
def test_batched_periodic_geometry_is_required_and_mutually_exclusive(geometry):
    operations = (
        lambda: akd.v_k_nearest_periodic(None, [], k=1, **geometry),
        lambda: akd.v_clamp2nearest([], [0, 0], **geometry),
    )
    for operation in operations:
        with pytest.raises(TypeError, match="Specify exactly one"):
            operation()


@pytest.mark.parametrize(
    "cell", [[[1, 2], [2, 4]], [[1, np.inf], [0, 1]], [[1, 0]], np.zeros((4, 4))]
)
def test_invalid_cell_is_rejected_even_with_empty_inputs(cell):
    with pytest.raises(ValueError, match="cell"):
        akd.v_k_nearest_periodic(None, [], k=1, cell=cell)


def test_batched_cell_empty_inputs():
    cell = [[1, 0.5], [0, 1]]
    assert akd.v_k_nearest_periodic(None, [], k=2, cell=cell) == []
    assert akd.v_clamp2nearest([], [0, 0], cell=cell) == []


def test_rectangular_search_preserves_point_identity_across_cached_cells():
    # These are distinct nodes, including the coincident points and periodic images.
    points = np.array([[0, 0], [0, 0], [1, 0], [0.2, 0.3], [1.4, -0.1]])
    tree = akd.build_tree_2d(points)
    rhombus = np.array([[1, -0.5], [0, np.sqrt(3) / 2]])
    other_rhombus = rhombus * 2
    skewed = np.array([[1, 2], [0, 1]])
    queries = [[0.01, 0.02], [0.32, 0.18]]
    indices = np.array(list(product(range(-4, 5), repeat=2)))

    unique_points, point_counts = np.unique(points, axis=0, return_counts=True)

    for cell in (rhombus, other_rhombus, skewed, rhombus[:, ::-1], rhombus):
        result = akd.v_k_nearest_periodic(tree, queries, k=len(points) + 1, cell=cell)
        images = points[:, None, :] + indices @ cell.T
        for query, neighbors in zip(queries, result, strict=True):
            distances = np.linalg.norm(images - query, axis=-1).min(axis=1)
            unique_neighbors, neighbor_counts = np.unique(
                neighbors, axis=0, return_counts=True
            )
            np.testing.assert_array_equal(unique_neighbors, unique_points)
            np.testing.assert_array_equal(neighbor_counts, point_counts)
            ids = [
                np.flatnonzero((points == point).all(axis=1))[0] for point in neighbors
            ]
            np.testing.assert_allclose(distances[ids], np.sort(distances), atol=1e-14)
