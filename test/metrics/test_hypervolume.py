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

"""Tests of ``metrics/hypervolume.py``: the public function and the choice of backend."""

import itertools
import subprocess
import sys
import warnings
from unittest import mock

import numpy as np
import qiskit_addon_opt_mapper.optionals as _optionals
from qiskit_addon_opt_mapper.exceptions import OptimizationError
from qiskit_addon_opt_mapper.metrics import hypervolume
from qiskit_addon_opt_mapper.problems import MultiObjectiveProblem, ObjSense

from ..optimization_test_case import OptimizationTestCase
from .helpers import HYPERVOLUME_MODULE, NoNumbaTestCase, brute_force, random_front


class TestHypervolumeValues(NoNumbaTestCase):
    """Hand-computed values and agreement with inclusion-exclusion."""

    def test_single_point(self):
        """A single point covers the box up to the reference point."""
        self.assertAlmostEqual(hypervolume([[2.0, 2.0]], [0.0, 0.0], sense="max"), 4.0)
        self.assertAlmostEqual(hypervolume([[-2.0, -2.0]], [0.0, 0.0], sense="min"), 4.0)

    def test_two_objectives(self):
        """Two non-dominated points: boxes 3 and 4 overlap in 2."""
        self.assertAlmostEqual(hypervolume([[3.0, 1.0], [2.0, 2.0]], [0.0, 0.0], sense="max"), 5.0)

    def test_staircase_two_objectives(self):
        """Three points on a staircase: boxes 3, 4 and 3, pair overlaps 2, 2 and 1, triple 1."""
        values = [[3.0, 1.0], [2.0, 2.0], [1.0, 3.0]]
        self.assertAlmostEqual(hypervolume(values, [0.0, 0.0], sense="max"), 6.0)

    def test_three_objectives(self):
        """Boxes 0.5 and 0.25 overlap in 0.125."""
        values = [[0.0, 0.0, 0.5], [0.5, 0.5, 0.0]]
        self.assertAlmostEqual(hypervolume(values, [1.0, 1.0, 1.0], sense="min"), 0.625)

    def test_four_objectives(self):
        """Boxes 0.5 and 0.125 overlap in 0.0625."""
        values = [[0.0, 0.0, 0.0, 0.5], [0.5, 0.5, 0.5, 0.0]]
        self.assertAlmostEqual(hypervolume(values, np.ones(4), sense="min"), 0.5625)

    def test_one_objective(self):
        """With one objective the hypervolume is the distance of the best point to the reference."""
        self.assertAlmostEqual(hypervolume([[0.25], [0.5]], [1.0], sense="min"), 0.75)

    def test_matches_brute_force(self):
        """Random fronts with 2 to 5 objectives agree with inclusion-exclusion, also when shifted."""
        rng = np.random.default_rng(11)
        for n_objectives, (scale, shift) in itertools.product(
            (2, 3, 4, 5), ((1.0, 0.0), (3.0, -5.0))
        ):
            with self.subTest(n_objectives=n_objectives, scale=scale, shift=shift):
                values = random_front(rng, 7, n_objectives) * scale + shift
                reference = np.full(n_objectives, 1.0 * scale + shift)
                self.assertAlmostEqual(
                    hypervolume(values, reference, sense="min"), brute_force(values, reference)
                )

    def test_dominated_points_do_not_change_value(self):
        """Dominated and duplicate points inside the reference point are harmless."""
        base = [[0.2, 0.8], [0.8, 0.2]]
        with_extra = [[0.2, 0.8], [0.8, 0.2], [0.9, 0.9], [0.2, 0.8], [0.2, 0.9]]
        self.assertAlmostEqual(hypervolume(with_extra, [1.0, 1.0], sense="min"), 0.28)
        self.assertAlmostEqual(hypervolume(base, [1.0, 1.0], sense="min"), 0.28)

    def test_dominated_points_with_many_objectives(self):
        """Dominated and duplicate points do not change the value for 3 to 5 objectives."""
        rng = np.random.default_rng(8)
        for n_objectives in (3, 4, 5):
            with self.subTest(n_objectives=n_objectives):
                front = random_front(rng, 5, n_objectives)
                dominated = front[rng.integers(0, 5, 4)] + rng.uniform(
                    0.0, 0.004, (4, n_objectives)
                )
                values = np.vstack([front, dominated, front[:2]])
                reference = np.ones(n_objectives)
                self.assertAlmostEqual(
                    hypervolume(values, reference, sense="min"), brute_force(front, reference)
                )

    def test_mirrored_data_gives_same_value(self):
        """Maximizing mirrored values equals minimizing the originals."""
        rng = np.random.default_rng(3)
        for n_objectives in (2, 3, 4):
            with self.subTest(n_objectives=n_objectives):
                values = random_front(rng, 6, n_objectives)
                reference = np.ones(n_objectives)
                self.assertAlmostEqual(
                    hypervolume(values, reference, sense="min"),
                    hypervolume(-values, -reference, sense="max"),
                )

    def test_mixed_senses(self):
        """One value per objective: minimize the first, maximize the second."""
        minimized = hypervolume([[0.2, -0.2], [0.8, -0.8]], [1.0, 0.0], sense="min")
        mixed = hypervolume([[0.2, 0.2], [0.8, 0.8]], [1.0, 0.0], sense=["min", "max"])
        self.assertAlmostEqual(mixed, minimized)
        self.assertAlmostEqual(mixed, 0.28)

    def test_sense_spellings(self):
        """ObjSense members, strings of any case, lists, tuples and 1-D arrays are accepted."""
        for sense in (
            ObjSense.MAXIMIZE,
            "MAX",
            "Maximize",
            [ObjSense.MAXIMIZE, "max"],
            ("max", "max"),
            np.array(["max", "max"]),
            np.array([ObjSense.MAXIMIZE, ObjSense.MAXIMIZE], dtype=object),
        ):
            with self.subTest(sense=sense):
                self.assertAlmostEqual(hypervolume([[2.0, 2.0]], [0.0, 0.0], sense=sense), 4.0)

    def test_mixed_senses_from_array(self):
        """A string array with one entry per objective is read like a list."""
        values = [[0.2, 0.2], [0.8, 0.8]]
        self.assertAlmostEqual(
            hypervolume(values, [1.0, 0.0], sense=np.array(["min", "max"])), 0.28
        )

    def test_array_like_inputs(self):
        """Tuples are accepted as well as arrays."""
        self.assertAlmostEqual(hypervolume(((0.5, 0.5),), (1.0, 1.0), sense="min"), 0.25)

    def test_input_is_not_modified(self):
        """The arrays passed in are left unchanged by the sense conversion."""
        values = np.array([[3.0, 1.0], [2.0, 2.0]])
        reference = np.array([0.0, 0.0])
        hypervolume(values, reference, sense="max")
        np.testing.assert_array_equal(values, [[3.0, 1.0], [2.0, 2.0]])
        np.testing.assert_array_equal(reference, [0.0, 0.0])

    def test_returns_float(self):
        """The result is a Python float, also for an empty set."""
        self.assertIsInstance(hypervolume([[0.5, 0.5]], [1.0, 1.0], sense="min"), float)
        self.assertIsInstance(hypervolume(np.empty((0, 2)), [1.0, 1.0], sense="min"), float)


class TestHypervolumeOutsideReference(NoNumbaTestCase):
    """Points that are not inside the reference point."""

    def test_outside_point_is_excluded_with_warning(self):
        """A point worse than the reference in one objective is dropped, and a warning counts it."""
        with self.assertWarnsRegex(UserWarning, "1 point.*outside the reference point"):
            result = hypervolume([[0.2, 0.8], [1.2, 0.2]], [1.0, 1.0], sense="min")
        self.assertAlmostEqual(result, 0.16)

    def test_all_outside_returns_zero(self):
        """If every point is outside, the result is 0.0 with a warning."""
        with self.assertWarnsRegex(UserWarning, "2 point.*outside the reference point"):
            result = hypervolume([[1.2, 0.5], [1.3, 0.4]], [1.0, 1.0], sense="min")
        self.assertEqual(result, 0.0)

    def test_point_equal_to_reference_is_excluded(self):
        """A point equal to the reference in every objective encloses nothing."""
        with self.assertWarnsRegex(UserWarning, "1 point"):
            result = hypervolume([[1.0, 1.0], [0.5, 0.5]], [1.0, 1.0], sense="min")
        self.assertAlmostEqual(result, 0.25)

    def test_outside_with_maximization(self):
        """The test is made after converting to minimization."""
        with self.assertWarnsRegex(UserWarning, "1 point"):
            result = hypervolume([[2.0, 2.0], [-1.0, 3.0]], [0.0, 0.0], sense="max")
        self.assertAlmostEqual(result, 4.0)

    def test_tie_in_one_objective_is_kept_silently(self):
        """A point that ties the reference in one objective but is better in another is kept."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = hypervolume([[0.5, 1.0], [0.2, 0.8]], [1.0, 1.0], sense="min")
        self.assertAlmostEqual(result, 0.16)

    def test_raise_instead_of_excluding(self):
        """With exclude_outside_reference=False, outside points raise ValueError."""
        with self.assertRaisesRegex(ValueError, "1 point.*outside the reference point"):
            hypervolume(
                [[0.2, 0.8], [1.2, 0.2]], [1.0, 1.0], sense="min", exclude_outside_reference=False
            )

    def test_no_error_when_nothing_is_outside(self):
        """exclude_outside_reference=False is silent when all points are inside."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = hypervolume(
                [[0.5, 0.5]], [1.0, 1.0], sense="min", exclude_outside_reference=False
            )
        self.assertAlmostEqual(result, 0.25)

    def test_empty_input_returns_zero_without_warning(self):
        """No points means zero hypervolume, with or without a reference point."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for reference in ([1.0, 1.0, 1.0], None):
                with self.subTest(reference=reference):
                    self.assertEqual(hypervolume(np.empty((0, 3)), reference, sense="min"), 0.0)

    def test_warning_points_at_caller(self):
        """The warning is attributed to the calling file."""
        with self.assertWarns(UserWarning) as context:
            hypervolume([[1.2, 0.5]], [1.0, 1.0], sense="min")
        self.assertEqual(context.filename, __file__)


class TestHypervolumeDefaultReferencePoint(NoNumbaTestCase):
    """Without a reference point, the worst value of each objective is used (the nadir point)."""

    def test_default_is_nadir(self):
        """The default equals passing the worst value of each objective, ``None`` included."""
        values = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]
        self.assertAlmostEqual(hypervolume(values, sense="min"), 0.25)
        self.assertEqual(hypervolume(values, None, sense="min"), hypervolume(values, sense="min"))
        self.assertAlmostEqual(hypervolume(values, [1.0, 1.0], sense="min"), 0.25)
        self.assertAlmostEqual(hypervolume(values, sense="max"), 0.25)
        self.assertAlmostEqual(hypervolume(values, [0.0, 0.0], sense="max"), 0.25)

    def test_default_with_mixed_senses(self):
        """The nadir is taken per objective, using that objective's sense.

        With the first objective minimized and the second maximized, the nadir is (2, 1). In
        minimization form the points are (0, -4), (1, -1) and (2, -3) against the reference
        (2, -1), which gives 1 * 3 + 1 * 3 + 0 = 6.
        """
        values = [[0.0, 4.0], [1.0, 1.0], [2.0, 3.0]]
        senses = ["min", "max"]
        self.assertAlmostEqual(hypervolume(values, sense=senses), 6.0)
        self.assertAlmostEqual(hypervolume(values, [2.0, 1.0], sense=senses), 6.0)

    def test_default_does_not_warn_for_a_front(self):
        """Points that sit on the nadir in one objective are kept and no warning is raised."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            hypervolume([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]], sense="min")

    def test_default_with_two_extreme_points_is_zero(self):
        """Two points leave no dominated area against their own nadir."""
        self.assertEqual(hypervolume([[0.0, 1.0], [1.0, 0.0]], sense="min"), 0.0)

    def test_default_with_single_point_is_zero_and_warns(self):
        """A single point is tied with its own nadir in every objective, so it is excluded."""
        with self.assertWarnsRegex(UserWarning, "1 point"):
            self.assertEqual(hypervolume([[0.5, 0.5]], sense="min"), 0.0)

    def test_default_warning_asks_for_a_reference_point(self):
        """With no reference point given, the warning does not tell the user to move one."""
        with self.assertWarnsRegex(UserWarning, "default reference point.*Pass a reference_point"):
            hypervolume([[0.5, 0.5]], sense="min")
        with self.assertWarnsRegex(UserWarning, "Move the reference point further away"):
            hypervolume([[0.5, 0.5]], [0.5, 0.5], sense="min")

    def test_default_depends_on_the_points(self):
        """Adding a dominated point that moves the nadir changes the value of the same front.

        The extra point moves the nadir from (1, 1) to (2, 1). Strips of the front against it:
        width 0.5 and height 0.5 from x = 0.5, then width 1 and height 1 from x = 1, so 1.25.
        """
        front = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]
        self.assertAlmostEqual(hypervolume(front, sense="min"), 0.25)
        self.assertAlmostEqual(hypervolume([*front, [2.0, 0.9]], sense="min"), 1.25)

    def test_default_rejects_nan(self):
        """NaN is rejected when the reference point is derived."""
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            hypervolume([[np.nan, 0.5]], sense="min")


class TestHypervolumeValidation(OptimizationTestCase):
    """Input validation. None of these needs a backend."""

    def test_values_must_be_two_dimensional(self):
        """A flat array and a 3-D array are rejected."""
        for values in ([0.5, 0.5], np.ones((2, 2, 2)), []):
            with self.subTest(shape=np.shape(values)), self.assertRaisesRegex(ValueError, "shape"):
                hypervolume(values, [1.0, 1.0], sense="min")

    def test_values_need_an_objective(self):
        """Shape (n, 0) is rejected."""
        with self.assertRaisesRegex(ValueError, "n_objectives >= 1"):
            hypervolume(np.empty((3, 0)), [], sense="min")

    def test_reference_point_dimension_mismatch(self):
        """The reference point must have one entry per objective."""
        with self.assertRaisesRegex(ValueError, r"reference_point must have shape \(2,\)"):
            hypervolume([[0.5, 0.5]], [1.0, 1.0, 1.0], sense="min")
        with self.assertRaisesRegex(ValueError, "reference_point"):
            hypervolume([[0.5, 0.5]], [[1.0, 1.0]], sense="min")

    def test_nan_and_infinity(self):
        """NaN and infinity are rejected in values and in the reference point."""
        for values, reference in (
            ([[np.nan, 0.5]], [1.0, 1.0]),
            ([[np.inf, 0.5]], [1.0, 1.0]),
            ([[0.5, 0.5]], [np.nan, 1.0]),
            ([[0.5, 0.5]], [1.0, -np.inf]),
        ):
            with (
                self.subTest(values=values, reference=reference),
                self.assertRaisesRegex(ValueError, "NaN or infinity"),
            ):
                hypervolume(values, reference, sense="min")

    def test_non_numeric_values(self):
        """Values that are not numbers are rejected by NumPy."""
        with self.assertRaises(ValueError):
            hypervolume([["a", "b"]], [1.0, 1.0], sense="min")

    def test_sense_sequence_length(self):
        """A sequence of senses needs one entry per objective."""
        for sense in (["min"], ["min", "min", "min"], np.array(["min"])):
            with (
                self.subTest(sense=sense),
                self.assertRaisesRegex(ValueError, "one entry per objective"),
            ):
                hypervolume([[0.5, 0.5]], [1.0, 1.0], sense=sense)

    def test_invalid_sense(self):
        """Unknown strings and non-sense objects raise OptimizationError."""
        for sense in ("smallest", "", True, 1, None, ["min", "up"], np.array(["min", "up"])):
            with self.subTest(sense=sense), self.assertRaises(OptimizationError):
                hypervolume([[0.5, 0.5]], [1.0, 1.0], sense=sense)

    def test_sense_is_required_and_keyword_only(self):
        """There is no default sense, and neither it nor the filter option can be positional."""
        with self.assertRaises(TypeError):
            hypervolume([[0.5, 0.5]], [1.0, 1.0])  # pylint: disable=missing-kwoa
        with self.assertRaises(TypeError):
            hypervolume([[0.5, 0.5]], [1.0, 1.0], "min")  # pylint: disable=too-many-function-args
        with self.assertRaises(TypeError):
            hypervolume([[0.5, 0.5]], [1.0, 1.0], "min", False)  # pylint: disable=too-many-function-args

    def test_validation_runs_before_backend_use(self):
        """Bad input is rejected even when the backend is selected."""
        with (
            mock.patch.object(_optionals, "HAS_NUMBA", True),
            self.assertRaisesRegex(ValueError, "NaN or infinity"),
        ):
            hypervolume([[np.nan, 0.5, 0.5]], np.ones(3), sense="min")


class TestNonDominated(OptimizationTestCase):
    """The removal of dominated points that runs before slicing."""

    @staticmethod
    def _rows(points):
        return sorted(map(tuple, np.asarray(points).tolist()))

    def test_removes_dominated_and_duplicate_points(self):
        """Points beaten in every objective and repeated points are dropped."""
        points = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
        kept = HYPERVOLUME_MODULE._non_dominated(points)  # pylint: disable=protected-access
        self.assertEqual(self._rows(kept), [(0.0, 3.0, 1.0), (1.0, 1.0, 1.0)])

    def test_points_that_tie_in_one_objective_are_kept(self):
        """Neither of two points that tie in one objective and differ in another beats the other."""
        points = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0], [1.0, 2.0, 4.0]])
        kept = HYPERVOLUME_MODULE._non_dominated(points)  # pylint: disable=protected-access
        self.assertEqual(self._rows(kept), [(1.0, 2.0, 3.0), (1.0, 3.0, 2.0)])

    def test_a_front_is_unchanged(self):
        """Mutually non-dominated points all stay."""
        front = random_front(np.random.default_rng(4), 20, 4)
        kept = HYPERVOLUME_MODULE._non_dominated(front)  # pylint: disable=protected-access
        self.assertEqual(self._rows(kept), self._rows(front))

    def test_matches_pairwise_comparison(self):
        """On data full of ties, the result equals the points that no other point is <= to."""
        rng = np.random.default_rng(6)
        for n_objectives in (3, 4, 5):
            with self.subTest(n_objectives=n_objectives):
                points = np.unique(rng.integers(0, 6, (60, n_objectives)).astype(float), axis=0)
                beaten = (points[:, None, :] <= points[None, :, :]).all(axis=2)
                np.fill_diagonal(beaten, False)
                expected = points[~beaten.any(axis=0)]
                kept = HYPERVOLUME_MODULE._non_dominated(points)  # pylint: disable=protected-access
                self.assertEqual(self._rows(kept), self._rows(expected))


class TestHypervolumeBackendSelection(OptimizationTestCase):
    """Which implementation is used. Runs without numba by replacing the backend function."""

    def test_numba_used_for_four_or_more_objectives(self):
        """With numba available, 4 or more objectives are sent to it, in minimization sense."""
        with (
            mock.patch.object(_optionals, "HAS_NUMBA", True),
            mock.patch.object(
                HYPERVOLUME_MODULE, "_hypervolume_numba", return_value=42.0
            ) as backend,
        ):
            result = hypervolume([[2.0, 2.0, 2.0, 2.0]], [0.0, 0.0, 0.0, 0.0], sense="max")
        self.assertEqual(result, 42.0)
        points, reference = backend.call_args.args
        np.testing.assert_array_equal(points, [[-2.0, -2.0, -2.0, -2.0]])
        np.testing.assert_array_equal(reference, [-0.0, -0.0, -0.0, -0.0])

    def test_numba_receives_derived_reference_and_only_non_dominated_points(self):
        """The nadir point and the filtered points reach the compiled backend."""
        values = [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], [1.5, 2.0, 3.5, 4.0]]
        with (
            mock.patch.object(_optionals, "HAS_NUMBA", True),
            mock.patch.object(
                HYPERVOLUME_MODULE, "_hypervolume_numba", return_value=7.0
            ) as backend,
        ):
            result = hypervolume(values, sense="min")
        self.assertEqual(result, 7.0)
        points, reference = backend.call_args.args
        self.assertEqual(sorted(map(tuple, points.tolist())), [tuple(row) for row in values[:2]])
        np.testing.assert_array_equal(reference, [2.0, 2.0, 4.0, 4.0])

    def test_numpy_used_for_two_and_three_objectives_even_with_numba(self):
        """Up to three objectives never go to numba, because the NumPy code is as fast."""
        with (
            mock.patch.object(_optionals, "HAS_NUMBA", True),
            mock.patch.object(HYPERVOLUME_MODULE, "_hypervolume_numba") as backend,
        ):
            two = hypervolume([[2.0, 2.0]], [0.0, 0.0], sense="max")
            three = hypervolume([[2.0, 2.0, 2.0]], [0.0, 0.0, 0.0], sense="max")
        backend.assert_not_called()
        self.assertAlmostEqual(two, 4.0)
        self.assertAlmostEqual(three, 8.0)

    def test_numpy_used_without_numba(self):
        """Without numba, four objectives use the NumPy code."""
        with (
            mock.patch.object(_optionals, "HAS_NUMBA", False),
            mock.patch.object(HYPERVOLUME_MODULE, "_hypervolume_numba") as backend,
        ):
            result = hypervolume(
                [[0.0, 0.0, 0.0, 0.5], [0.5, 0.5, 0.5, 0.0]], np.ones(4), sense="min"
            )
        backend.assert_not_called()
        self.assertAlmostEqual(result, 0.5625)

    def test_import_does_not_load_numba(self):
        """Importing the package and calling hypervolume on two objectives never imports numba."""
        code = (
            "import sys\n"
            "import qiskit_addon_opt_mapper\n"
            "from qiskit_addon_opt_mapper.metrics import hypervolume\n"
            "hypervolume([[0.5, 0.5]], [1.0, 1.0], sense='min')\n"
            "assert 'numba' not in sys.modules\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


class TestHypervolumeWithMultiObjectiveProblem(NoNumbaTestCase):
    """Objective values and senses taken from a ``MultiObjectiveProblem``."""

    def setUp(self):
        super().setUp()
        self.problem = MultiObjectiveProblem("two_objectives")
        self.problem.binary_var("x")
        self.problem.binary_var("y")
        self.problem.add_objective(linear={"x": 1, "y": 2}, sense="min", name="cost")
        self.problem.add_objective(linear={"x": 2, "y": 1}, sense="max", name="gain")
        self.senses = [objective.sense for objective in self.problem.objectives]

    def _all_values(self):
        assignments = itertools.product([0.0, 1.0], repeat=self.problem.get_num_vars())
        return np.array(
            [
                [objective.evaluate(list(x)) for objective in self.problem.objectives]
                for x in assignments
            ]
        )

    def test_hand_computed_value_with_mixed_senses(self):
        """Cost is minimized and gain is maximized; the staircase below has area 7.

        The assignments give (cost, gain) = (0, 0), (2, 1), (1, 2) and (3, 3). The point (2, 1)
        is dominated by (1, 2). Measured from cost 4 and gain 0, the front covers a strip of width
        1 and height 0, one of width 2 and height 2, and one of width 1 and height 3: 0 + 4 + 3.
        Passing every assignment, dominated ones included, gives the same value.
        """
        values = self._all_values()
        self.assertEqual(values.shape, (4, 2))
        self.assertAlmostEqual(hypervolume(values, [4.0, 0.0], sense=self.senses), 7.0)
        front = values[[0, 2, 3]]
        self.assertAlmostEqual(hypervolume(front, [4.0, 0.0], sense=self.senses), 7.0)


if __name__ == "__main__":
    import unittest

    unittest.main()
