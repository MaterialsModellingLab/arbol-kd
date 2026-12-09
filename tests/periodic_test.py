# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from itertools import product

import arbol_kd as akd
import numpy as np
import pytest


def test_k_nearest_periodic_2d():
    """
    Test the k-nearest neighbors search in a 2D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    box = np.array([[0.0, 2.1], [0.0, 2.1]])
    tree = akd.build_tree_2d(points)

    # Query for the k-nearest neighbors of a point
    query = np.array([1.2, 1.2])
    k = 3
    actual = akd.k_nearest_periodic(tree, query, box, k)

    # Check if the nearest neighbors are correct
    expect = np.array([[1.0, 1.0], [3.0, 3.0], [2.0, 2.0]])
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_clamp2periodic_box_2d():
    """
    Test the clamping of periodic boundary conditions in a 2D KDTree.
    """
    # Create a KDTree with some points
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    box = np.array([[0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    actual = akd.clamp2periodic_box(points, box)

    # Check if the clamped point is correct
    expect = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.9, 0.9]])
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_clamp2nearest_2d():
    """
    Test the clamping of nearest neighbor search in a 2D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    box = np.array([[0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    query = np.array([2.0, 2.0])
    actual = akd.clamp2nearest(points, query, box)

    # Check if the nearest neighbor is clamped correctly
    expect = np.array([[2.1, 2.1], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_k_nearest_periodic_3d():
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
    query = np.array([1.2, 1.2, 1.2])
    k = 3
    actual = akd.k_nearest_periodic(tree, query, box, k)

    # Check if the nearest neighbors are correct
    expect = np.array([[1, 1, 1], [3, 3, 3], [2, 2, 2]])
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_clamp2periodic_box_3d():
    """
    Test the clamping of periodic boundary conditions in a 3D KDTree.
    """
    # Create a KDTree with some points
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    )
    box = np.array([[0.0, 2.1], [0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    actual = akd.clamp2periodic_box(points, box)

    # Check if the clamped point is correct
    expect = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.9, 0.9, 0.9]]
    )
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_clamp2nearest_3d():
    """
    Test the clamping of nearest neighbor search in a 3D KDTree with periodic boundary conditions.
    """
    # Create a KDTree with some points
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    )
    box = np.array([[0.0, 2.1], [0.0, 2.1], [0.0, 2.1]])

    # Query for the nearest neighbor of a point outside the box
    query = np.array([2.0, 2.0, 2.0])
    actual = akd.clamp2nearest(points, query, box)

    # Check if the nearest neighbor is clamped correctly
    expect = np.array(
        [[2.1, 2.1, 2.1], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    )
    assert np.allclose(actual, expect), f"Expected {expect}, got {actual}"


def test_k_nearest_periodic_orders_by_minimum_image_distance():
    tree = akd.build_tree_2d(np.array([[0.2, 0.5], [0.9, 0.5]]))
    query = np.array([0.01, 0.5])
    box = np.array([[0.0, 1.0], [0.0, 1.0]])

    actual = akd.k_nearest_periodic(tree, query, box, k=2)

    np.testing.assert_array_equal(actual, [[0.9, 0.5], [0.2, 0.5]])


def test_k_nearest_periodic_finds_point_multiple_box_lengths_away():
    tree = akd.build_tree_2d(np.array([[0.3, 0.5], [2.01, 0.5]]))
    query = np.array([0.01, 0.5])
    box = np.array([[0.0, 1.0], [0.0, 1.0]])

    actual = akd.k_nearest_periodic(tree, query, box, k=1)

    np.testing.assert_array_equal(actual, [[2.01, 0.5]])


if __name__ == "__main__":
    pytest.main([__file__])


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
def test_cell_neighbors_and_clamping_match_image_enumeration(build_tree, cell):
    rng = np.random.default_rng(850)
    dimension = len(cell)
    points = rng.random((24, dimension)) @ cell.T
    queries = rng.random((4, dimension)) @ cell.T
    queries[1] += cell @ np.arange(8, 8 + dimension)
    points[0] -= cell @ np.arange(4, 4 + dimension)
    tree = build_tree(points)

    translations = np.array(list(product(range(-20, 21), repeat=dimension))) @ cell.T
    for query in queries:
        images = points[:, None, :] + translations
        distance_sq = np.sum((images - query) ** 2, axis=-1)
        nearest_indices = distance_sq.argmin(axis=1)
        order = np.argsort(distance_sq.min(axis=1))
        nearest_images = images[np.arange(len(points)), nearest_indices]

        for k in [0, 1, 8, len(points) + 2]:
            np.testing.assert_array_equal(
                akd.k_nearest_periodic(tree, query, k=k, cell=cell.tolist()),
                points[order[:k]],
            )
        np.testing.assert_allclose(
            akd.clamp2nearest(points, query, cell=cell), nearest_images, atol=1e-12
        )


def test_nearest_cell_image_can_require_a_shift_beyond_adjacent_images():
    cell = [[1, 8], [0, 1]]
    query = [0, 0]
    points = [[4.1, 0.48], [0, 0.5]]
    tree = akd.build_tree_2d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, k=1, cell=cell), points[:1]
    )
    np.testing.assert_allclose(
        akd.clamp2nearest(points[:1], query, cell=cell), [[0.1, 0.48]]
    )


def test_cell_search_counts_duplicate_points_separately():
    cell = [[2, 1], [0, 2]]
    points = [[0.1, 0], [0.1, 0], [1, 0]]
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(akd.build_tree_2d(points), [0, 0], k=2, cell=cell),
        points[:2],
    )


def test_clamp2periodic_cell_with_origin():
    cell = np.array([[2, 1], [0, 2]])
    origin = np.array([3, -2])
    fractional = np.array([[1.25, -0.25], [0.25, 0.25], [-1, 2]])
    points = origin + fractional @ cell.T
    expected = (fractional % 1) @ cell.T
    np.testing.assert_allclose(
        akd.clamp2periodic_cell(points, cell=cell, origin=origin), origin + expected
    )
    np.testing.assert_allclose(
        akd.clamp2periodic_cell(points - origin, cell=cell), expected
    )


@pytest.mark.parametrize("geometry", [{}, {"box": "invalid", "cell": "invalid"}])
def test_periodic_geometry_is_required_and_mutually_exclusive(geometry):
    operations = (
        lambda: akd.k_nearest_periodic(None, [0, 0], k=1, **geometry),
        lambda: akd.clamp2nearest([], [0, 0], **geometry),
    )
    for operation in operations:
        with pytest.raises(TypeError, match="Specify exactly one"):
            operation()


def test_cell_empty_inputs():
    cell = [[1, 0.5], [0, 1]]
    assert akd.k_nearest_periodic(None, [0, 0], k=2, cell=cell).shape == (0, 2)
    assert akd.clamp2nearest([], [0, 0], cell=cell).shape == (0, 2)
    assert akd.clamp2periodic_cell([], cell=cell).shape == (0, 2)


@pytest.mark.parametrize(
    "cell",
    [
        np.diag([1.0, 2.0, 1_000_000.0]),
        [[1.0, 0.25, 0.3], [0.0, 2.0, 0.4], [0.0, 0.0, 1_000_000.0]],
    ],
)
def test_elongated_cell_search_and_clamping(cell):
    points = np.array([[0.375, 0, 490_000], [0.125, 0, 490_000]])
    points[1] += np.asarray(cell) @ [1, 1, 0]
    query = [0, 0, 0]
    tree = akd.build_tree_3d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, k=1, cell=cell), points[1:]
    )
    np.testing.assert_allclose(
        akd.clamp2nearest(points, query, cell=cell),
        [[0.375, 0, 490_000], [0.125, 0, 490_000]],
    )


@pytest.mark.parametrize("cell", [np.eye(2), [[1.0, -0.5], [0, np.sqrt(3) / 2]]])
def test_cached_cell_search_wraps_points_and_queries_before_rotating(cell):
    points = np.array([[3 * 2.0**47 + 0.125, 0], [0.15, 0]])
    queries = [[0, 0], [5 * 2.0**47, 0]]
    tree = akd.build_tree_2d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, queries[0], k=1, cell=cell), points[:1]
    )
    for neighbors in akd.v_k_nearest_periodic(tree, queries, k=1, cell=cell):
        np.testing.assert_array_equal(neighbors, points[:1])


def test_skewed_cell_search_wraps_stored_points_and_queries():
    cell = [[1, 0.25], [0, 1]]
    period_shift = 2.0**52
    points = [[0, 0.25], [period_shift, 0.125]]
    tree = akd.build_tree_2d(points)
    expected = points[::-1]

    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, [0, 0], k=2, cell=cell), expected
    )
    for neighbors in akd.v_k_nearest_periodic(
        tree, [[0, 0], [-period_shift, 0]], k=2, cell=cell
    ):
        np.testing.assert_array_equal(neighbors, expected)


def test_cell_rank_check_accepts_orthogonal_columns_of_different_scales():
    cell = [[1, 0], [0, 1e16]]
    points = [[1.25, 1e16]]
    np.testing.assert_array_equal(
        akd.clamp2nearest(points, [0, 0], cell=cell), [[0.25, 0]]
    )
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(akd.build_tree_2d(points), [0, 0], k=1, cell=cell),
        points,
    )


def test_clamp2periodic_cell_wraps_lower_faces_consistently():
    cell = np.array([[3, -7], [6, -5]])
    fractional = [[1, 0], [0, 0.25], [-2, 0.25], [0.25, 1]]
    expected = np.array([[0, 0], [0, 0.25], [0, 0.25], [0.25, 0]]) @ cell.T
    origin = [7, -3]
    points = np.asarray(fractional) @ cell.T + origin
    np.testing.assert_allclose(
        akd.clamp2periodic_cell(points, cell=cell, origin=origin), expected + origin
    )


def test_large_shear_does_not_expand_periodic_image_search():
    # Bound the subprocess so a regression cannot stall the test suite.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import arbol_kd as akd
import numpy as np

cell = [[1, 10_000_000], [0, 1]]
points = [[0, 0.49], [0, 0.48]]
query = [0, 0]
tree = akd.build_tree_2d(points)
np.testing.assert_array_equal(
    akd.k_nearest_periodic(tree, query, k=1, cell=cell), points[1:]
)
np.testing.assert_allclose(akd.clamp2nearest(points, query, cell=cell), points)
""",
        ],
        check=True,
        timeout=10,
    )
