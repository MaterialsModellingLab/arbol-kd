# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

from itertools import product
from math import remainder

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

    translations = np.array(list(product(range(-16, 17), repeat=dimension))) @ cell.T
    images = points[:, None, :] + translations
    for query in queries:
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


def test_clamp2periodic_cell_with_origin():
    cell = np.array([[3, -7], [6, -5]])
    origin = np.array([7, -3])
    fractional = np.array([[1.25, -0.25], [0.25, 0.25], [1, 0], [-2, 0.25], [0.25, 1]])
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
        lambda: akd.v_k_nearest_periodic(None, [], k=1, **geometry),
        lambda: akd.v_clamp2nearest([], [0, 0], **geometry),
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
def test_cell_search_handles_large_periodic_translations(cell):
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


def test_basis_reduction_preserves_small_residual_from_large_translation():
    cell = [[0.1, 1e14], [0, 1]]
    points = [[0, 1], [0.001, 0]]
    query = [0, 0]
    tree = akd.build_tree_2d(points)

    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, k=1, cell=cell), points[1:]
    )
    # 0.1 as a binary64 value exceeds the exact decimal 0.1.
    np.testing.assert_allclose(
        akd.clamp2nearest(points[:1], query, cell=cell),
        [[0.005551115123125783, 0]],
    )


def test_cell_search_preserves_distances_with_large_shared_offset():
    offset = 1e14
    points = [[offset - 0.15625, 0], [offset - 0.140625, 0]]
    query = [offset, 0]
    cell = [[0.1, 0], [0, 1]]
    tree = akd.build_tree_2d(points)

    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, k=2, cell=cell), points[::-1]
    )
    (neighbors,) = akd.v_k_nearest_periodic(tree, [query], k=2, cell=cell)
    np.testing.assert_array_equal(neighbors, points[::-1])


def test_cell_search_preserves_precision_for_distant_queries():
    offset = 1e14
    points = [[offset + 0.015625, 0], [offset + 0.046875, 0]]
    tree = akd.build_tree_2d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, [0.03, 0], k=2, cell=np.eye(2)), points
    )


@pytest.mark.parametrize(
    ("wrap", "geometry"),
    [
        (akd.clamp2periodic_box, {"box": [[0, 0.1], [0, 1]]}),
        (akd.clamp2periodic_cell, {"cell": [[0.1, 0], [0, 1]]}),
    ],
    ids=["box", "cell"],
)
def test_periodic_operations_preserve_small_residuals(wrap, geometry):
    points = [[1e14 - 18 / 64, 0], [1e14 - 7 / 64, 0]]
    query = [0, 0]
    expected = [[remainder(x, 0.1), 0] for x, _ in points]
    np.testing.assert_allclose(
        akd.clamp2nearest(points, query, **geometry), expected, rtol=0, atol=1e-15
    )

    # For a box, the closer point is in the left subtree. Rounding the
    # interval remainder can overestimate its distance and prune it.
    tree = akd.build_tree_2d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, k=1, **geometry), points[:1]
    )

    wrap_points = [[points[0][0], 0.25], [-points[0][0], 0.25]]
    wrapped = [[x % 0.1, y] for x, y in wrap_points]
    np.testing.assert_allclose(
        wrap(wrap_points, **geometry), wrapped, rtol=0, atol=1e-15
    )


@pytest.mark.parametrize("cell", [[[20, 0], [0, 1]], [[20, 2], [0, 1]]])
def test_wrap_cell_preserves_points_already_inside(cell):
    points = [[1e-16, 0.25]]
    np.testing.assert_array_equal(
        akd.clamp2periodic_cell(points, cell=cell, origin=[-10, 0]), points
    )


def test_wrap_retains_nonzero_origin_for_large_coordinates():
    points = [[2.0**54, 0.25]]
    expected = [[1, 0.25]]
    np.testing.assert_array_equal(
        akd.clamp2periodic_box(points, [[0.25, 1.25], [0, 1]]), expected
    )
    np.testing.assert_array_equal(
        akd.clamp2periodic_cell(points, cell=np.eye(2), origin=[0.25, 0]), expected
    )


@pytest.mark.parametrize(
    "geometry",
    [{"box": [[0, 1], [0, 1]]}, {"cell": [[1, 0], [0, 1]]}],
    ids=["box", "cell"],
)
def test_periodic_search_retains_small_query_offset(geometry):
    points = [[2.0**54, 0], [0.4375, 0]]
    tree = akd.build_tree_2d(points)
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, [0.25, 0], k=1, **geometry), points[1:]
    )


@pytest.mark.parametrize(
    "geometry",
    [{"box": [[0, 1e12], [0, 1]]}, {"cell": [[1e12, 0], [0, 1]]}],
    ids=["box", "cell"],
)
def test_clamp2nearest_preserves_point_when_no_translation_is_needed(geometry):
    points = [[1e-7, 0]]
    np.testing.assert_array_equal(
        akd.clamp2nearest(points, [1e10, 0], **geometry), points
    )


def test_wrap_box_preserves_interior_and_uses_explicit_upper_bound():
    upper = 0.3
    points = [
        [1e-16, 1.25],
        [np.nextafter(upper, -np.inf), 0.25],
        [upper, 0.25],
        [np.nextafter(upper, np.inf), 0.25],
    ]
    expected = [[1e-16, 0.25], points[1], [-10, 0.25], [-10, 0.25]]
    np.testing.assert_array_equal(
        akd.clamp2periodic_box(points, [[-10, upper], [0, 1]]), expected
    )


def test_skewed_cell_preserves_remainder_after_many_periods():
    cell = [[1, 0.125], [0, 0.1]]
    y = 1e14 - 18 / 64
    points = [[0, y]]
    remainder_y = y % 0.1
    np.testing.assert_allclose(
        akd.clamp2periodic_cell(points, cell=cell),
        [[0.375, remainder_y]],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        akd.clamp2nearest(points, [0, 0], cell=cell),
        [[0.125, remainder_y - 0.2]],
        rtol=0,
        atol=1e-15,
    )


if __name__ == "__main__":
    pytest.main([__file__])
