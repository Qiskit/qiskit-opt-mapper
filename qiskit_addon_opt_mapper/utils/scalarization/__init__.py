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

"""Scalarization utilities.

Scalarization utilities (:mod:`qiskit_addon_opt_mapper.utils.scalarization`)
==============================================================================

.. currentmodule:: qiskit_addon_opt_mapper.utils.scalarization

Weight vectors for combining several objectives into one, for example in a weighted-sum sweep.
Every weight vector is non-negative and sums to one, so it is a point on the unit simplex.

Weight generation
-----------------

.. autosummary::
   :toctree: ../stubs/
   :nosignatures:

   simplex_grid
   random_uniform_simplex

"""

from .weight_generation import random_uniform_simplex, simplex_grid

__all__ = ["random_uniform_simplex", "simplex_grid"]
