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

"""Helpers shared by the hypervolume tests."""

import itertools
import sys
from unittest import mock

import numpy as np
import qiskit_addon_opt_mapper.optionals as _optionals
from qiskit_addon_opt_mapper.metrics import hypervolume

from ..optimization_test_case import OptimizationTestCase

# ``metrics.hypervolume`` is the function, so the module is looked up by name.
HYPERVOLUME_MODULE = sys.modules[hypervolume.__module__]


def brute_force(points, reference_point):
    """Inclusion-exclusion hypervolume for minimization. Exponential, for small sets only."""
    total = 0.0
    for size in range(1, len(points) + 1):
        for subset in itertools.combinations(range(len(points)), size):
            corner = points[list(subset)].max(axis=0)
            total += (-1) ** (size + 1) * np.prod(reference_point - corner)
    return total


def random_front(rng, n_points, n_objectives):
    """Mutually non-dominated points on a sphere, all inside the unit reference point."""
    raw = np.abs(rng.standard_normal((n_points, n_objectives)))
    return 0.99 * raw / np.linalg.norm(raw, axis=1, keepdims=True)


class NoNumbaTestCase(OptimizationTestCase):
    """Test case that forces the built-in NumPy implementation, so no backend is needed."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(_optionals, "HAS_NUMBA", False)
        patcher.start()
        self.addCleanup(patcher.stop)
