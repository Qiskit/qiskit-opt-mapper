# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Optimization Add-on module for Qiskit.

===========================================================
Optimization Add-on module (:mod:`qiskit_addon_opt_mapper`)
===========================================================
"""

import warnings

from .exceptions import AlgorithmError, OptimizationError
from .infinity import INFINITY
from .problems.optimization_problem import OptimizationProblem

warnings.warn(
    "The qiskit-addon-opt-mapper package has been deprecated upon its final release, "
    "v0.1.1.  It has been renamed to qiskit-opt-mapper.  Install qiskit-opt-mapper and "
    "import from qiskit_opt_mapper to receive further updates.",
    category=DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "INFINITY",
    "AlgorithmError",
    "OptimizationError",
    "OptimizationProblem",
]
