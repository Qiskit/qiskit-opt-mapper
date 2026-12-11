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

"""Tests of ``metrics/_hypervolume_numba.py``. They are skipped when numba is not installed."""

import importlib
import unittest
from unittest import mock

import numpy as np
import qiskit_addon_opt_mapper.optionals as _optionals
from qiskit_addon_opt_mapper.metrics import hypervolume

from ..optimization_test_case import OptimizationTestCase
from .helpers import HYPERVOLUME_MODULE, brute_force, random_front


@unittest.skipIf(not _optionals.HAS_NUMBA, "numba not available.")
class TestHypervolumeNumba(OptimizationTestCase):
    """The compiled code agrees with the NumPy code and with inclusion-exclusion."""

    def test_hand_computed_values(self):
        """Hand-computed values through the numba path."""
        self.assertAlmostEqual(
            hypervolume([[0.0, 0.0, 0.0, 0.5], [0.5, 0.5, 0.5, 0.0]], np.ones(4), sense="min"),
            0.5625,
        )
        self.assertAlmostEqual(
            hypervolume(
                [[0.0, 0.0, 0.0, 0.0, 0.5], [0.5, 0.5, 0.5, 0.5, 0.0]], np.ones(5), sense="min"
            ),
            0.53125,
        )

    def test_agrees_with_numpy_implementation(self):
        """The compiled code and the NumPy code agree for 1 to 6 objectives."""
        rng = np.random.default_rng(21)
        for n_objectives in (1, 2, 3, 4, 5, 6):
            with self.subTest(n_objectives=n_objectives):
                values = random_front(rng, 1 if n_objectives == 1 else 25, n_objectives)
                reference = np.ones(n_objectives)
                self.assertAlmostEqual(
                    HYPERVOLUME_MODULE._hypervolume_numba(values, reference),  # pylint: disable=protected-access
                    HYPERVOLUME_MODULE._hypervolume_slicing(values, reference),  # pylint: disable=protected-access
                )

    def test_agrees_with_brute_force_on_dominated_input(self):
        """Dominated points in the input do not change the numba result."""
        rng = np.random.default_rng(8)
        for n_objectives in (4, 5, 6):
            with self.subTest(n_objectives=n_objectives):
                front = random_front(rng, 5, n_objectives)
                extra = front[rng.integers(0, 5, 4)] + rng.uniform(0.0, 0.004, (4, n_objectives))
                reference = np.ones(n_objectives)
                self.assertAlmostEqual(
                    hypervolume(np.vstack([front, extra]), reference, sense="min"),
                    brute_force(front, reference),
                )

    def test_tie_in_last_objective(self):
        """Points that share the last objective value are handled."""
        values = np.array([[0.1, 0.4, 0.2, 0.5], [0.4, 0.1, 0.3, 0.5], [0.3, 0.3, 0.1, 0.6]])
        reference = np.ones(4)
        self.assertAlmostEqual(
            hypervolume(values, reference, sense="min"), brute_force(values, reference)
        )

    def test_maximization_through_numba(self):
        """Mirrored data gives the same value through numba."""
        values = random_front(np.random.default_rng(2), 10, 4)
        reference = np.ones(4)
        self.assertAlmostEqual(
            hypervolume(values, reference, sense="min"),
            hypervolume(-values, -reference, sense="max"),
        )

    def test_outside_points_are_filtered_before_numba(self):
        """Points outside the reference point are excluded before the compiled code runs."""
        values = [[0.0, 0.0, 0.0, 0.5], [0.5, 0.5, 0.5, 0.0], [1.2, 0.1, 0.1, 0.1]]
        with self.assertWarnsRegex(UserWarning, "1 point"):
            result = hypervolume(values, np.ones(4), sense="min")
        self.assertAlmostEqual(result, 0.5625)


@unittest.skipIf(not _optionals.HAS_NUMBA, "numba not available.")
class TestHypervolumeNumbaSource(OptimizationTestCase):
    """Run the numba module as plain Python, so that its lines are traced by coverage."""

    def setUp(self):
        super().setUp()
        import numba  # pylint: disable=import-outside-toplevel
        from qiskit_addon_opt_mapper.metrics import (  # pylint: disable=import-outside-toplevel
            _hypervolume_numba,
        )

        self._module = _hypervolume_numba
        self.addCleanup(importlib.reload, _hypervolume_numba)
        self.addCleanup(setattr, numba.config, "DISABLE_JIT", numba.config.DISABLE_JIT)
        numba.config.DISABLE_JIT = True
        importlib.reload(_hypervolume_numba)

    def test_interpreted_code_agrees_with_numpy_implementation(self):
        """With the JIT disabled, the same code gives the NumPy result for 1 to 5 objectives."""
        rng = np.random.default_rng(5)
        for n_objectives in (1, 2, 3, 4, 5):
            with self.subTest(n_objectives=n_objectives):
                values = random_front(rng, 1 if n_objectives == 1 else 12, n_objectives)
                reference = np.ones(n_objectives)
                self.assertAlmostEqual(
                    self._module.hypervolume_numba(values, reference),
                    HYPERVOLUME_MODULE._hypervolume_slicing(values, reference),  # pylint: disable=protected-access
                )

    def test_interpreted_code_handles_ties_in_last_objective(self):
        """Points that share the last objective value add no slice."""
        values = np.array([[0.1, 0.4, 0.2, 0.5], [0.4, 0.1, 0.3, 0.5], [0.3, 0.3, 0.1, 0.6]])
        reference = np.ones(4)
        self.assertAlmostEqual(
            self._module.hypervolume_numba(values, reference),
            brute_force(values, reference),
        )


@unittest.skipIf(not _optionals.HAS_NUMBA, "numba not available.")
class TestHypervolumeNumbaCache(OptimizationTestCase):
    """Compiling works when numba cannot write its cache."""

    def setUp(self):
        super().setUp()
        import numba  # pylint: disable=import-outside-toplevel
        from qiskit_addon_opt_mapper.metrics import (  # pylint: disable=import-outside-toplevel
            _hypervolume_numba,
        )

        self._numba = numba
        self._module = _hypervolume_numba

    def test_falls_back_to_no_cache_when_no_folder_is_writable(self):
        """If numba raises ``RuntimeError`` for ``cache=True``, the function is compiled uncached."""
        calls = []

        def njit_without_cache_folder(*args, **kwargs):
            calls.append(kwargs)
            if kwargs.get("cache"):
                raise RuntimeError("cannot cache function: no locator available")
            return self._numba.njit(*args, **kwargs)

        with mock.patch.object(self._module, "njit", njit_without_cache_folder):
            compiled = self._module._compile(lambda x: x + 1.0)  # pylint: disable=protected-access

        self.assertEqual([call["cache"] for call in calls], [True, False])
        self.assertEqual(compiled(1.0), 2.0)

    def test_tries_to_cache_first(self):
        """With a writable folder, the function is compiled with ``cache=True`` only once."""
        with mock.patch.object(self._module, "njit", wraps=self._numba.njit) as recorder:
            self._module._compile(lambda x: x)  # pylint: disable=protected-access
        recorder.assert_called_once_with(cache=True)


if __name__ == "__main__":
    unittest.main()
