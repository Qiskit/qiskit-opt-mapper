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

"""Test the OptimizationSolver base-class helpers."""

from qiskit_addon_opt_mapper.problems import OptimizationProblem
from qiskit_addon_opt_mapper.solvers.solver import OptimizationSolver


def test_eigenvector_to_solutions_fval_is_python_float():
    """Each SolutionSample built from an eigenvector carries a plain float fval.

    This checks the ``SolutionSample.fval`` contract. It does not detect removal of the
    ``float(...)`` cast in ``generate_solution``, since ``OptimizationObjective.evaluate``
    already returns a ``float`` for 1-D input; the cast is there to narrow the
    ``float | ndarray`` return type.
    """
    qubo = OptimizationProblem()
    qubo.binary_var("x0")
    qubo.binary_var("x1")
    qubo.minimize(linear={"x0": 1.0}, quadratic={("x0", "x1"): -2.0})

    solutions = OptimizationSolver._eigenvector_to_solutions(  # pylint: disable=protected-access
        {"00": 0.5, "01": 0.5, "10": 0.5, "11": 0.5}, qubo
    )

    assert len(solutions) == 4
    for sample in solutions:
        assert type(sample.fval) is float  # pylint: disable=unidiomatic-typecheck
        assert sample.fval == qubo.objective.evaluate(sample.x)
