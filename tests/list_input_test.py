# Copyright (c) 2025 Materials Modelling Lab, The University of Tokyo
# SPDX-License-Identifier: Apache-2.0

import arbol_kd as akd
import numpy as np
import pytest


@pytest.mark.parametrize("dimension", [2, 3])
def test_list_inputs_match_array_inputs(dimension):
    build_tree = akd.build_tree_2d if dimension == 2 else akd.build_tree_3d
    points = [[0] * dimension, [1] * dimension, [3] * dimension]
    query = [0.2] * dimension
    queries = [query, [3.8] * dimension]
    box = [[0, 4]] * dimension

    tree = build_tree(points)
    points_array = np.asarray(points)
    array_tree = build_tree(points_array)
    query_array = np.asarray(query)
    queries_array = np.asarray(queries)
    box_array = np.asarray(box)

    np.testing.assert_array_equal(
        akd.k_nearest(tree, query, 1), akd.k_nearest(array_tree, query_array, 1)
    )
    np.testing.assert_array_equal(
        akd.v_k_nearest(tree, queries, 1),
        akd.v_k_nearest(array_tree, queries_array, 1),
    )
    np.testing.assert_array_equal(
        akd.k_nearest_periodic(tree, query, box, 1),
        akd.k_nearest_periodic(array_tree, query_array, box_array, 1),
    )
    np.testing.assert_array_equal(
        akd.v_k_nearest_periodic(tree, queries, box, 1),
        akd.v_k_nearest_periodic(array_tree, queries_array, box_array, 1),
    )
    np.testing.assert_array_equal(
        akd.clamp2periodic_box(points, box),
        akd.clamp2periodic_box(points_array, box_array),
    )
    np.testing.assert_array_equal(
        akd.clamp2nearest(points, query, box),
        akd.clamp2nearest(points_array, query_array, box_array),
    )
    np.testing.assert_array_equal(
        akd.v_clamp2nearest([points], query, box),
        akd.v_clamp2nearest([points_array], query_array, box_array),
    )


@pytest.mark.parametrize("dimension", [2, 3])
def test_search_returns_empty_results_for_empty_tree_or_zero_k(dimension):
    build_tree = akd.build_tree_2d if dimension == 2 else akd.build_tree_3d
    query = [0.2] * dimension
    points = [[0] * dimension, [1] * dimension]

    for tree, k in ((build_tree(np.empty((0, dimension))), 1), (build_tree(points), 0)):
        assert akd.k_nearest(tree, query, k).shape == (0, dimension)
        results = akd.v_k_nearest(tree, [query, query], k)
        assert [result.shape for result in results] == [(0, dimension)] * 2


@pytest.mark.parametrize("dimension", [2, 3])
def test_v_clamp2nearest_accepts_empty_batch_and_query_keyword(dimension):
    query = [0.2] * dimension
    box = [[0, 4]] * dimension
    points_list = [[[0] * dimension], [[1] * dimension, [2] * dimension]]

    assert akd.v_clamp2nearest([], query=query, box=box) == []
    actual = akd.v_clamp2nearest(points_list, query=query, box=box)
    for points, result in zip(points_list, actual, strict=True):
        np.testing.assert_array_equal(result, akd.clamp2nearest(points, query, box))
