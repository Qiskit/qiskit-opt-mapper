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

"""Problem serialization.

Serialization (:mod:`qiskit_addon_opt_mapper.utils.serialization`)
==================================================================

.. currentmodule:: qiskit_addon_opt_mapper.utils.serialization

Dictionary and JSON serialization of
:class:`~qiskit_addon_opt_mapper.OptimizationProblem` and
:class:`~qiskit_addon_opt_mapper.MultiObjectiveProblem`. Most users call the methods
:meth:`~qiskit_addon_opt_mapper.BaseOptimizationProblem.to_dict`,
:meth:`~qiskit_addon_opt_mapper.BaseOptimizationProblem.from_dict`,
:meth:`~qiskit_addon_opt_mapper.BaseOptimizationProblem.to_json` and
:meth:`~qiskit_addon_opt_mapper.BaseOptimizationProblem.from_json` of the problem classes.

Schema (version 1)
------------------

A serialized problem is a dictionary with the fields ``format``
(``"qiskit_opt_mapper.problem"``), ``version``, ``type`` (``"OptimizationProblem"`` or
``"MultiObjectiveProblem"``), ``name``, ``status`` (``"VALID"`` or ``"INFEASIBLE"``),
``metadata``, ``variables``, ``objectives``, ``linear_constraints``,
``quadratic_constraints`` and ``higher_order_constraints``.

* A variable is ``{"name", "vartype", "lowerbound", "upperbound"}``. Its index is its position.
* An objective is ``{"name", "sense", "constant", "linear", "quadratic", "higher_order"}``.
* A constraint is ``{"name", "sense", "rhs", ...}`` with ``linear`` for linear constraints,
  ``linear`` and ``quadratic`` for quadratic constraints, and all three parts for higher-order
  constraints.
* ``linear`` is ``{"representation", "terms": [[i, coeff], ...]}`` and ``quadratic`` is
  ``{"representation", "terms": [[i, j, coeff], ...]}`` with ``i <= j``. ``higher_order`` is
  ``{"<order>": [[[i, j, k, ...], coeff], ...]}``. Only nonzero coefficients are stored and
  variables are referenced by index.
* Enumerations are stored by name, e.g., ``"BINARY"``, ``"LE"`` or ``"MAXIMIZE"``.

Functions
---------

.. autosummary::
   :toctree: ../stubs/
   :nosignatures:

   problem_to_dict
   problem_from_dict
   problem_to_json
   problem_from_json
"""

from ._codec import (
    FORMAT,
    SCHEMA_VERSION,
    problem_from_dict,
    problem_from_json,
    problem_to_dict,
    problem_to_json,
)

__all__ = [
    "FORMAT",
    "SCHEMA_VERSION",
    "problem_from_dict",
    "problem_from_json",
    "problem_to_dict",
    "problem_to_json",
]
