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

import numpy as np
import pytest
from qiskit_addon_opt_mapper.utils.scalarization import random_uniform_simplex, simplex_grid

SUM_TOLERANCE = 1e-12

_VALID_ARGUMENTS = {
    simplex_grid: {"num_objectives": 3, "num_points_per_axis": 3},
    random_uniform_simplex: {"num_objectives": 3, "num_samples": 3},
}
_OUT_OF_RANGE_ARGUMENTS = [
    (simplex_grid, "num_objectives", [0, -1]),
    (simplex_grid, "num_points_per_axis", [1, 0, -4]),
    (random_uniform_simplex, "num_objectives", [0, -2]),
    (random_uniform_simplex, "num_samples", [0, -1]),
]
_NON_INTEGER_ARGUMENTS = [
    (simplex_grid, "num_objectives", [2.0, "3", None, True]),
    (simplex_grid, "num_points_per_axis", [3.0, "3", None, True]),
    (random_uniform_simplex, "num_objectives", [1.5, "3", None, True]),
    (random_uniform_simplex, "num_samples", [2.0, "3", None, True]),
]

# Every composition of 4 into 3 parts, divided by 4.
_QUARTER_SPACING_ROWS = (
    np.array(
        [
            [0, 0, 4],
            [0, 1, 3],
            [0, 2, 2],
            [0, 3, 1],
            [0, 4, 0],
            [1, 0, 3],
            [1, 1, 2],
            [1, 2, 1],
            [1, 3, 0],
            [2, 0, 2],
            [2, 1, 1],
            [2, 2, 0],
            [3, 0, 1],
            [3, 1, 0],
            [4, 0, 0],
        ]
    )
    / 4
)


def _sorted_rows(array: np.ndarray) -> np.ndarray:
    return array[np.lexsort(array.T[::-1])]


class TestWeightsOnSimplex:
    """Properties shared by both generators."""

    @pytest.mark.parametrize(
        "weights",
        [
            *(pytest.param(simplex_grid(m, 6), id=f"grid-{m}") for m in [1, 2, 3, 5]),
            *(
                pytest.param(random_uniform_simplex(m, 200, seed=1), id=f"random-{m}")
                for m in [1, 2, 3, 7, 100]
            ),
        ],
    )
    def test_rows_are_valid_weights(self, weights):
        assert weights.dtype == np.float64
        assert (weights >= 0.0).all()
        assert (weights <= 1.0).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=SUM_TOLERANCE, rtol=0)

    @pytest.mark.parametrize(
        ("function", "argument", "value"),
        [
            pytest.param(function, argument, value, id=f"{function.__name__}-{argument}-{value!r}")
            for function, argument, values in _OUT_OF_RANGE_ARGUMENTS
            for value in values
        ],
    )
    def test_out_of_range_argument_raises_value_error(self, function, argument, value):
        with pytest.raises(ValueError, match=argument):
            function(**{**_VALID_ARGUMENTS[function], argument: value})

    @pytest.mark.parametrize(
        ("function", "argument", "value"),
        [
            pytest.param(function, argument, value, id=f"{function.__name__}-{argument}-{value!r}")
            for function, argument, values in _NON_INTEGER_ARGUMENTS
            for value in values
        ],
    )
    def test_non_integer_argument_raises_type_error(self, function, argument, value):
        with pytest.raises(TypeError, match=argument):
            function(**{**_VALID_ARGUMENTS[function], argument: value})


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

    @pytest.mark.parametrize(
        ("num_objectives", "num_points_per_axis", "expected"),
        [
            pytest.param(2, 3, [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]], id="two-objectives"),
            pytest.param(
                3,
                3,
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.5, 0.5],
                    [0.0, 1.0, 0.0],
                    [0.5, 0.0, 0.5],
                    [0.5, 0.5, 0.0],
                    [1.0, 0.0, 0.0],
                ],
                id="three-objectives",
            ),
            pytest.param(3, 5, _QUARTER_SPACING_ROWS, id="quarter-spacing"),
            pytest.param(4, 2, np.eye(4), id="minimum-resolution-gives-vertices"),
            pytest.param(20, 2, np.eye(20), id="many-objectives"),
            *(
                pytest.param(1, points, [[1.0]], id=f"single-objective-{points}")
                for points in (2, 3, 10)
            ),
        ],
    )
    def test_grid_matches_hand_checked_rows(self, num_objectives, num_points_per_axis, expected):
        grid = simplex_grid(num_objectives, num_points_per_axis)
        np.testing.assert_array_equal(_sorted_rows(grid), _sorted_rows(np.array(expected)))

    @pytest.mark.parametrize(
        ("num_objectives", "num_points_per_axis"), [(2, 5), (3, 4), (4, 6), (5, 3)]
    )
    def test_rows_are_in_lexicographic_ascending_order(self, num_objectives, num_points_per_axis):
        grid = simplex_grid(num_objectives, num_points_per_axis)
        np.testing.assert_array_equal(grid, _sorted_rows(grid))

    def test_rows_are_unique(self):
        grid = simplex_grid(4, 6)
        assert len(np.unique(grid, axis=0)) == len(grid)

    @pytest.mark.parametrize("num_objectives", [2, 3, 6])
    def test_vertices_are_included(self, num_objectives):
        grid = simplex_grid(num_objectives, 4)
        for vertex in np.eye(num_objectives):
            assert (grid == vertex).all(axis=1).any()

    def test_large_grid_does_not_build_full_product(self):
        # The full product would have 11**10 (about 2.6e10) rows and could not be built.
        grid = simplex_grid(10, 11)
        assert grid.shape == (math.comb(19, 9), 10)

    def test_accepts_numpy_integers(self):
        grid = simplex_grid(np.int64(3), np.int32(3))
        assert grid.shape == (6, 3)


class TestRandomUniformSimplex:
    @pytest.mark.parametrize(
        ("num_objectives", "num_samples"), [(1, 1), (1, 5), (2, 10), (3, 100), (10, 7), (50, 3)]
    )
    def test_shape(self, num_objectives, num_samples):
        samples = random_uniform_simplex(num_objectives, num_samples, seed=0)
        assert samples.shape == (num_samples, num_objectives)

    def test_single_objective_is_all_ones(self):
        samples = random_uniform_simplex(1, 4, seed=0)
        np.testing.assert_array_equal(samples, np.ones((4, 1)))

    def test_seed_controls_result(self):
        first = random_uniform_simplex(4, 20, seed=7)
        np.testing.assert_array_equal(first, random_uniform_simplex(4, 20, seed=7))
        assert not np.array_equal(first, random_uniform_simplex(4, 20, seed=8))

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
