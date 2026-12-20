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

"""Structural comparison of optimization problems.

The comparison is on values only: the internal storage
:class:`~qiskit_addon_opt_mapper.problems.Representation` of an expression is ignored, so a
problem stored with CSR coefficients equals the same problem stored with dense coefficients.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def _terms(element: Any) -> frozenset:
    """Returns the nonzero terms of an objective or constraint as a hashable set.

    Zero coefficients are dropped and the storage representation is not visible, because
    ``==`` treats a missing coefficient as zero and ignores the representation.
    """
    terms = {("linear", k, v) for k, v in element.linear.to_dict().items() if v != 0}
    if hasattr(element, "quadratic"):
        terms |= {("quadratic", k, v) for k, v in element.quadratic.to_dict().items() if v != 0}
    if hasattr(element, "higher_order"):
        terms |= {
            (order, k, v)
            for order, expr in element.higher_order.items()
            for k, v in expr.to_dict().items()
            if v != 0
        }
    return frozenset(terms)


def problem_hash(problem: Any) -> int:
    """Hashes the content of an optimization problem, consistently with exact ``==``.

    The hash covers the class, name, status, variables, objectives and constraints.

    Args:
        problem: The problem to hash.

    Returns:
        The hash value.
    """
    return hash(
        (
            type(problem),
            problem.name,
            problem.status,
            tuple((v.name, v.vartype, v.lowerbound, v.upperbound) for v in problem.variables),
            tuple((o.name, o.sense, o.constant, _terms(o)) for o in problem.iter_objectives()),
            tuple(
                tuple((c.name, c.sense, c.rhs, _terms(c)) for c in constraints)
                for constraints in (
                    problem.linear_constraints,
                    problem.quadratic_constraints,
                    problem.higher_order_constraints,
                )
            ),
        )
    )


def problems_isclose(a: Any, b: Any, rel_tol: float, abs_tol: float) -> bool:
    """Checks whether two optimization problems are equal up to a numerical tolerance.

    Compares the class, name, status, variables, objectives (in order) and
    constraints (per kind, in order). The metadata is not compared. Numbers ``x`` and ``y`` are
    compared like in
    :func:`math.isclose`; all other values must match exactly. With
    ``rel_tol = abs_tol = 0`` the comparison is exact.

    Args:
        a: The first problem.
        b: The second problem.
        rel_tol: The relative tolerance.
        abs_tol: The absolute tolerance.

    Returns:
        ``True`` if the problems are equal up to the tolerance.
    """

    def close(x: float, y: float) -> bool:
        return math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)

    def dicts_close(x: Mapping[Any, float], y: Mapping[Any, float]) -> bool:
        """Compares sparse coefficient dictionaries, treating a missing key as zero."""
        return all(close(x.get(k, 0.0), y.get(k, 0.0)) for k in x.keys() | y.keys())

    def higher_order_close(x: Mapping[int, Any], y: Mapping[int, Any]) -> bool:
        """Compares ``{order: HigherOrderExpression}`` dictionaries, ignoring empty orders."""
        return all(
            dicts_close(x[k].to_dict() if k in x else {}, y[k].to_dict() if k in y else {})
            for k in x.keys() | y.keys()
        )

    def expressions_close(x: Any, y: Any) -> bool:
        """Compares the linear, quadratic and higher-order parts of an objective or constraint."""
        if not dicts_close(x.linear.to_dict(), y.linear.to_dict()):
            return False
        if hasattr(x, "quadratic") and not dicts_close(
            x.quadratic.to_dict(), y.quadratic.to_dict()
        ):
            return False
        return not hasattr(x, "higher_order") or higher_order_close(x.higher_order, y.higher_order)

    def objectives_close(x: Any, y: Any) -> bool:
        return (
            x.name == y.name
            and x.sense == y.sense
            and close(x.constant, y.constant)
            and expressions_close(x, y)
        )

    def constraints_close(x: Any, y: Any) -> bool:
        return (
            x.name == y.name
            and x.sense == y.sense
            and close(x.rhs, y.rhs)
            and expressions_close(x, y)
        )

    def variables_close(x: Any, y: Any) -> bool:
        return (
            x.name == y.name
            and x.vartype == y.vartype
            and close(x.lowerbound, y.lowerbound)
            and close(x.upperbound, y.upperbound)
        )

    def lists_close(x: list, y: list, item_close: Any) -> bool:
        return len(x) == len(y) and all(item_close(i, j) for i, j in zip(x, y, strict=True))

    return (
        type(a) is type(b)
        and a.name == b.name
        and a.status == b.status
        and lists_close(a.variables, b.variables, variables_close)
        and lists_close(list(a.iter_objectives()), list(b.iter_objectives()), objectives_close)
        and lists_close(a.linear_constraints, b.linear_constraints, constraints_close)
        and lists_close(a.quadratic_constraints, b.quadratic_constraints, constraints_close)
        and lists_close(a.higher_order_constraints, b.higher_order_constraints, constraints_close)
    )
