# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for simplex weight generation."""

import math
import time

import numpy as np
import pytest
from qiskit_addon_opt_mapper.utils.scalarization import random_uniform_simplex, simplex_grid

SUM_TOLERANCE = 1e-12


def _sorted_rows(array: np.ndarray) -> np.ndarray:
    return array[np.lexsort(array.T[::-1])]


class TestSimplexGrid:
    @pytest.mark.parametrize(
        ("num_objectives", "num_points_per_axis"),
        [(1, 2), (2, 2), (2, 11), (3, 2), (3, 5), (3, 51), (4, 7), (5, 11), (8, 4)],
    )
    def test_row_count_matches_stars_and_bars(self, num_objectives, num_points_per_axis):
        divisions = num_points_per_axis - 1
        grid = simplex_grid(num_objectives, num_points_per_axis)
        expected_rows = math.comb(divisions + num_objectives - 1, num_objectives - 1)
        assert grid.shape == (expected_rows, num_objectives)

    @pytest.mark.parametrize("num_objectives", [1, 2, 3, 5])
    def test_rows_are_valid_weights(self, num_objectives):
        grid = simplex_grid(num_objectives, 6)
        assert grid.dtype == np.float64
        assert (grid >= 0.0).all()
        assert (grid <= 1.0).all()
        np.testing.assert_allclose(grid.sum(axis=1), 1.0, atol=SUM_TOLERANCE, rtol=0)

    def test_rows_are_unique(self):
        grid = simplex_grid(4, 6)
        assert len(np.unique(grid, axis=0)) == len(grid)

    def test_two_objectives_hand_checked(self):
        grid = simplex_grid(2, 3)
        expected = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        np.testing.assert_array_equal(_sorted_rows(grid), _sorted_rows(expected))

    def test_three_objectives_hand_checked(self):
        grid = simplex_grid(3, 3)
        expected = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.5, 0.5],
                [0.0, 1.0, 0.0],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(_sorted_rows(grid), _sorted_rows(expected))

    def test_three_objectives_quarter_spacing(self):
        grid = simplex_grid(3, 5)
        assert len(grid) == 15
        assert {tuple(row) for row in grid} >= {(0.25, 0.25, 0.5), (0.75, 0.0, 0.25)}

    @pytest.mark.parametrize("num_objectives", [2, 3, 6])
    def test_vertices_are_included(self, num_objectives):
        grid = simplex_grid(num_objectives, 4)
        for vertex in np.eye(num_objectives):
            assert (grid == vertex).all(axis=1).any()

    @pytest.mark.parametrize("num_points_per_axis", [2, 3, 10])
    def test_single_objective_is_one_row(self, num_points_per_axis):
        grid = simplex_grid(1, num_points_per_axis)
        np.testing.assert_array_equal(grid, [[1.0]])

    def test_minimum_resolution_gives_only_vertices(self):
        grid = simplex_grid(4, 2)
        np.testing.assert_array_equal(_sorted_rows(grid), _sorted_rows(np.eye(4)))

    def test_many_objectives(self):
        grid = simplex_grid(20, 2)
        assert grid.shape == (20, 20)
        np.testing.assert_array_equal(_sorted_rows(grid), _sorted_rows(np.eye(20)))

    def test_large_grid_does_not_build_full_product(self):
        start = time.perf_counter()
        grid = simplex_grid(6, 11)
        elapsed = time.perf_counter() - start
        assert grid.shape == (math.comb(15, 5), 6)
        np.testing.assert_allclose(grid.sum(axis=1), 1.0, atol=SUM_TOLERANCE, rtol=0)
        assert elapsed < 5.0

    def test_accepts_numpy_integers(self):
        grid = simplex_grid(np.int64(3), np.int32(3))
        assert grid.shape == (6, 3)

    @pytest.mark.parametrize("num_objectives", [0, -1, 2.0, "3", None, True])
    def test_invalid_num_objectives(self, num_objectives):
        with pytest.raises(ValueError, match="num_objectives"):
            simplex_grid(num_objectives, 3)

    @pytest.mark.parametrize("num_points_per_axis", [1, 0, -4, 3.0, "3", None, True])
    def test_invalid_num_points_per_axis(self, num_points_per_axis):
        with pytest.raises(ValueError, match="num_points_per_axis"):
            simplex_grid(3, num_points_per_axis)


class TestRandomUniformSimplex:
    @pytest.mark.parametrize(
        ("num_objectives", "num_samples"), [(1, 1), (1, 5), (2, 10), (3, 100), (10, 7), (50, 3)]
    )
    def test_shape(self, num_objectives, num_samples):
        samples = random_uniform_simplex(num_objectives, num_samples, seed=0)
        assert samples.shape == (num_samples, num_objectives)

    @pytest.mark.parametrize("num_objectives", [1, 2, 3, 7, 100])
    def test_rows_are_valid_weights(self, num_objectives):
        samples = random_uniform_simplex(num_objectives, 200, seed=1)
        assert samples.dtype == np.float64
        assert (samples >= 0.0).all()
        np.testing.assert_allclose(samples.sum(axis=1), 1.0, atol=SUM_TOLERANCE, rtol=0)

    def test_single_objective_is_all_ones(self):
        samples = random_uniform_simplex(1, 4, seed=0)
        np.testing.assert_array_equal(samples, np.ones((4, 1)))

    def test_same_seed_is_reproducible(self):
        first = random_uniform_simplex(4, 20, seed=7)
        second = random_uniform_simplex(4, 20, seed=7)
        np.testing.assert_array_equal(first, second)

    def test_different_seeds_differ(self):
        first = random_uniform_simplex(4, 20, seed=1)
        second = random_uniform_simplex(4, 20, seed=2)
        assert not np.array_equal(first, second)

    def test_generator_seed_is_consumed(self):
        rng = np.random.default_rng(3)
        first = random_uniform_simplex(3, 5, seed=rng)
        second = random_uniform_simplex(3, 5, seed=rng)
        assert not np.array_equal(first, second)
        replay = np.random.default_rng(3)
        np.testing.assert_array_equal(first, random_uniform_simplex(3, 5, seed=replay))

    def test_none_seed_runs(self):
        samples = random_uniform_simplex(3, 5)
        assert samples.shape == (5, 3)

    def test_global_random_state_is_untouched(self):
        np.random.seed(123)
        expected = np.random.random(3)
        np.random.seed(123)
        random_uniform_simplex(3, 10, seed=5)
        random_uniform_simplex(3, 10)
        np.testing.assert_array_equal(np.random.random(3), expected)

    def test_samples_are_uniform_on_simplex(self):
        samples = random_uniform_simplex(3, 20000, seed=0)
        np.testing.assert_allclose(samples.mean(axis=0), 1 / 3, atol=0.01)
        # Any symmetric Dirichlet has this mean. The variance of one weight is 1/18 for the
        # uniform distribution on the 3-simplex, and about 0.14 for a concentration of 0.2.
        np.testing.assert_allclose(samples[:, 0].var(), 1 / 18, atol=0.005)

    @pytest.mark.parametrize("num_objectives", [0, -2, 1.5, "3", None, True])
    def test_invalid_num_objectives(self, num_objectives):
        with pytest.raises(ValueError, match="num_objectives"):
            random_uniform_simplex(num_objectives, 3)

    @pytest.mark.parametrize("num_samples", [0, -1, 2.0, "3", None, True])
    def test_invalid_num_samples(self, num_samples):
        with pytest.raises(ValueError, match="num_samples"):
            random_uniform_simplex(3, num_samples)
