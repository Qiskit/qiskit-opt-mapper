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

"""Dictionary and JSON codec for optimization problems (schema version 1).

Variables are referenced by index in all coefficient terms. Enumerations are stored by name.
Only nonzero coefficients are written. Quadratic terms are stored in the compressed
upper-triangle form used internally, i.e., ``i <= j``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...exceptions import OptimizationError
from ...problems.base_optimization_problem import BaseOptimizationProblem, OptimizationProblemStatus
from ...problems.constraint import ConstraintSense
from ...problems.linear_expression import Representation
from ...problems.multi_objective_problem import MultiObjectiveProblem
from ...problems.optimization_objective import ObjSense
from ...problems.optimization_problem import OptimizationProblem
from ...problems.variable import VarType

FORMAT = "qiskit_opt_mapper.problem"
"""Value of the ``format`` field of a serialized problem."""

SCHEMA_VERSION = 1
"""Value of the ``version`` field written by this module."""

_TYPES: dict[str, type[BaseOptimizationProblem]] = {
    "OptimizationProblem": OptimizationProblem,
    "MultiObjectiveProblem": MultiObjectiveProblem,
}


# --------------------------------------------------------------------------- encoding


def _num(value: Any, what: str) -> int | float:
    """Returns ``value`` as a plain, finite ``int`` or ``float``."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise OptimizationError(f"{what} must be a number, got {value!r}")
    out = int(value) if isinstance(value, int | np.integer) else float(value)
    if not math.isfinite(out):
        raise OptimizationError(f"{what} must be finite, got {value!r}")
    return out


def _encode_linear(expr: Any) -> dict[str, Any]:
    terms = sorted(expr.to_dict().items())
    return {
        "representation": expr.representation.value,
        "terms": [[int(i), _num(v, "linear coefficient")] for i, v in terms if v != 0],
    }


def _encode_quadratic(expr: Any) -> dict[str, Any]:
    requested = expr._requested_representation  # pylint: disable=protected-access
    terms = sorted(expr.to_dict().items())
    return {
        "representation": None if requested is None else requested.value,
        "terms": [
            [int(i), int(j), _num(v, "quadratic coefficient")] for (i, j), v in terms if v != 0
        ],
    }


def _encode_higher_order(orders: Mapping[int, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for order, expr in sorted(orders.items()):
        terms = sorted(expr.to_dict().items())
        if terms:
            out[str(order)] = [
                [[int(i) for i in key], _num(v, "higher-order coefficient")] for key, v in terms
            ]
    return out


def _encode_expressions(element: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"linear": _encode_linear(element.linear)}
    if hasattr(element, "quadratic"):
        out["quadratic"] = _encode_quadratic(element.quadratic)
    if hasattr(element, "higher_order"):
        out["higher_order"] = _encode_higher_order(element.higher_order)
    return out


def _encode_objective(obj: Any) -> dict[str, Any]:
    return {
        "name": obj.name,
        "sense": obj.sense.name,
        "constant": _num(obj.constant, "objective constant"),
        **_encode_expressions(obj),
    }


def _encode_constraint(con: Any) -> dict[str, Any]:
    return {
        "name": con.name,
        "sense": con.sense.name,
        "rhs": _num(con.rhs, "constraint rhs"),
        **_encode_expressions(con),
    }


def problem_to_dict(problem: BaseOptimizationProblem) -> dict[str, Any]:
    """Serializes ``problem`` into a JSON-compatible dictionary.

    Args:
        problem: The problem to serialize.

    Returns:
        A dictionary that follows schema version 1.

    Raises:
        OptimizationError: If a number is not finite, or if the metadata is not JSON-serializable.
    """
    try:
        # Round trip through json to validate and to normalize (e.g., tuples become lists).
        metadata = json.loads(json.dumps(problem.metadata, allow_nan=False))
    except (TypeError, ValueError) as ex:
        raise OptimizationError(f"The problem metadata is not JSON-serializable: {ex}") from ex
    return {
        "format": FORMAT,
        "version": SCHEMA_VERSION,
        "type": "MultiObjectiveProblem" if problem.is_multi_objective else "OptimizationProblem",
        "name": problem.name,
        "status": problem.status.name,
        "metadata": metadata,
        "variables": [
            {
                "name": var.name,
                "vartype": var.vartype.name,
                "lowerbound": _num(var.lowerbound, f"lower bound of {var.name}"),
                "upperbound": _num(var.upperbound, f"upper bound of {var.name}"),
            }
            for var in problem.variables
        ],
        "objectives": [_encode_objective(obj) for obj in problem.iter_objectives()],
        "linear_constraints": [_encode_constraint(c) for c in problem.linear_constraints],
        "quadratic_constraints": [_encode_constraint(c) for c in problem.quadratic_constraints],
        "higher_order_constraints": [
            _encode_constraint(c) for c in problem.higher_order_constraints
        ],
    }


# --------------------------------------------------------------------------- decoding


def _get(data: Any, key: str, kind: type | Any, where: str) -> Any:
    """Returns ``data[key]``, checking that it exists and has type ``kind``."""
    if not isinstance(data, dict):
        raise OptimizationError(f"{where} must be an object, got {type(data).__name__}")
    if key not in data:
        raise OptimizationError(f"{where} is missing the required field '{key}'")
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise OptimizationError(f"Field '{key}' of {where} has an invalid type")
    return value


def _enum(enum_cls: Any, data: dict, key: str, where: str) -> Any:
    name = _get(data, key, str, where)
    try:
        return enum_cls[name]
    except KeyError as ex:
        raise OptimizationError(f"Invalid {key} '{name}' in {where}") from ex


def _in_range(i: Any, n: int, where: str) -> int:
    if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
        raise OptimizationError(f"Invalid variable index {i!r} in {where}")
    return i


def _decode_terms(
    data: dict, arity: int, n: int, where: str
) -> tuple[Representation | None, dict[Any, int | float]]:
    """Decodes ``{"representation", "terms"}`` into a representation and a coefficient dict."""
    if "representation" not in data:
        raise OptimizationError(f"{where} is missing the required field 'representation'")
    rep_value = data["representation"]
    rep: Representation | None = None
    if rep_value is not None or arity == 1:
        try:
            rep = Representation(rep_value)
        except ValueError as ex:
            raise OptimizationError(f"Invalid representation {rep_value!r} in {where}") from ex
    coeffs: dict[Any, int | float] = {}
    for term in _get(data, "terms", list, where):
        if not isinstance(term, list) or len(term) != arity + 1:
            raise OptimizationError(f"Invalid term {term!r} in {where}")
        key = tuple(_in_range(i, n, where) for i in term[:arity])
        coeffs[key[0] if arity == 1 else key] = _num(term[arity], f"coefficient in {where}")
    return rep, coeffs


def _decode_higher_order(data: dict, n: int, where: str) -> dict[int, dict[tuple[int, ...], float]]:
    out: dict[int, dict[tuple[int, ...], float]] = {}
    for order_str, terms in data.items():
        try:
            order = int(order_str)
        except ValueError as ex:
            raise OptimizationError(f"Invalid higher-order key '{order_str}' in {where}") from ex
        if order < 3 or not isinstance(terms, list):
            raise OptimizationError(f"Invalid higher-order entry '{order_str}' in {where}")
        coeffs: dict[tuple[int, ...], float] = {}
        for term in terms:
            if not isinstance(term, list) or len(term) != 2 or not isinstance(term[0], list):
                raise OptimizationError(f"Invalid term {term!r} in {where}")
            key = tuple(_in_range(i, n, where) for i in term[0])
            if len(key) != order:
                raise OptimizationError(f"Term {term!r} does not have order {order} in {where}")
            coeffs[key] = coeffs.get(key, 0.0) + _num(term[1], f"coefficient in {where}")
        if coeffs:
            out[order] = coeffs
    return out


def _decode_expressions(data: dict, n: int, where: str, kind: str) -> dict[str, Any]:
    """Decodes the expression parts; ``kind`` is ``linear``, ``quadratic`` or ``higher_order``."""
    lin_rep, linear = _decode_terms(_get(data, "linear", dict, where), 1, n, f"{where}.linear")
    out: dict[str, Any] = {"linear": linear, "linear_representation": lin_rep}
    if kind in ("quadratic", "higher_order"):
        quad_rep, quad = _decode_terms(
            _get(data, "quadratic", dict, where), 2, n, f"{where}.quadratic"
        )
        out["quadratic"] = quad
        out["quadratic_representation"] = quad_rep
    if kind == "higher_order":
        out["higher_order"] = _decode_higher_order(
            _get(data, "higher_order", dict, where), n, f"{where}.higher_order"
        )
    return out


def _decode_variables(problem: BaseOptimizationProblem, variables: list) -> None:
    for k, var in enumerate(variables):
        where = f"variables[{k}]"
        # pylint: disable=protected-access
        problem._add_variable(
            _num(_get(var, "lowerbound", int | float, where), f"lower bound in {where}"),
            _num(_get(var, "upperbound", int | float, where), f"upper bound in {where}"),
            _enum(VarType, var, "vartype", where),
            _get(var, "name", str, where),
            internal=True,
        )


def _decode_objectives(problem: BaseOptimizationProblem, objectives: list, n: int) -> None:
    if not problem.is_multi_objective and len(objectives) != 1:
        raise OptimizationError("An OptimizationProblem must have exactly one objective")
    for k, obj in enumerate(objectives):
        where = f"objectives[{k}]"
        parts = _decode_expressions(obj, n, where, "higher_order")
        # pylint: disable=protected-access
        problem._append_or_set_objective_from_parts(
            _enum(ObjSense, obj, "sense", where),
            constant=_num(_get(obj, "constant", int | float, where), f"constant in {where}"),
            name=_get(obj, "name", str, where),
            **parts,
        )


def _decode_constraints(problem: BaseOptimizationProblem, data: dict[str, Any], n: int) -> None:
    kinds = (
        ("linear_constraints", "linear", problem.linear_constraint),
        ("quadratic_constraints", "quadratic", problem.quadratic_constraint),
        ("higher_order_constraints", "higher_order", problem.higher_order_constraint),
    )
    for key, kind, add in kinds:
        for k, con in enumerate(_get(data, key, list, "problem")):
            where = f"{key}[{k}]"
            parts = _decode_expressions(con, n, where, kind)
            if kind == "linear":
                parts["representation"] = parts.pop("linear_representation")
            add(
                sense=_enum(ConstraintSense, con, "sense", where),
                rhs=_num(_get(con, "rhs", int | float, where), f"rhs in {where}"),
                name=_get(con, "name", str, where),
                **parts,
            )


def problem_from_dict(
    data: dict[str, Any], cls: type[BaseOptimizationProblem] = BaseOptimizationProblem
) -> BaseOptimizationProblem:
    """Reconstructs a problem from a dictionary created by :func:`problem_to_dict`.

    Args:
        data: The serialized problem.
        cls: The class to instantiate. If it is the abstract
            :class:`~qiskit_addon_opt_mapper.BaseOptimizationProblem`, the class is chosen from
            the ``type`` field of ``data``.

    Returns:
        The reconstructed problem.

    Raises:
        OptimizationError: If ``data`` is malformed, uses an unsupported format or version, or
            does not describe a problem that ``cls`` can hold.
    """
    if _get(data, "format", str, "problem") != FORMAT:
        raise OptimizationError(f"Unsupported format: {data['format']!r}")
    version = _get(data, "version", int, "problem")
    if version != SCHEMA_VERSION:
        raise OptimizationError(
            f"Unsupported schema version {version}; this release reads version {SCHEMA_VERSION}"
        )
    type_name = _get(data, "type", str, "problem")
    if type_name not in _TYPES:
        raise OptimizationError(f"Unknown problem type: {type_name!r}")
    if cls is BaseOptimizationProblem:
        cls = _TYPES[type_name]
    elif cls is not _TYPES[type_name]:
        raise OptimizationError(f"Cannot create a {cls.__name__} from a {type_name}")

    problem = cls(name=_get(data, "name", str, "problem"))
    status = _enum(OptimizationProblemStatus, data, "status", "problem")
    metadata = _get(data, "metadata", dict, "problem")
    variables = _get(data, "variables", list, "problem")

    _decode_variables(problem, variables)
    n = len(variables)
    _decode_objectives(problem, _get(data, "objectives", list, "problem"), n)
    _decode_constraints(problem, data, n)
    # pylint: disable=protected-access
    problem._status = status
    problem.metadata = metadata
    return problem


# --------------------------------------------------------------------------- JSON


def problem_to_json(
    problem: BaseOptimizationProblem, filepath_or_buffer: str | os.PathLike | Any | None = None
) -> str | None:
    """Serializes ``problem`` to JSON.

    Args:
        problem: The problem to serialize.
        filepath_or_buffer: A file path or a writable text file object. If ``None``, the JSON
            string is returned.

    Returns:
        The JSON string if ``filepath_or_buffer`` is ``None``, otherwise ``None``.
    """
    text = json.dumps(problem_to_dict(problem), allow_nan=False)
    if filepath_or_buffer is None:
        return text
    if hasattr(filepath_or_buffer, "write"):
        filepath_or_buffer.write(text)
    else:
        with open(filepath_or_buffer, "w", encoding="utf-8") as file:
            file.write(text)
    return None


def problem_from_json(
    json_str_or_filepath: str | os.PathLike | Any,
    cls: type[BaseOptimizationProblem] = BaseOptimizationProblem,
) -> BaseOptimizationProblem:
    """Reconstructs a problem from JSON.

    Args:
        json_str_or_filepath: A JSON string, a path to a JSON file, or a readable text file
            object. A string is read as JSON if its first non-blank character is ``{``, and as a
            path otherwise.
        cls: The class to instantiate; see :func:`problem_from_dict`.

    Returns:
        The reconstructed problem.

    Raises:
        OptimizationError: If the JSON is invalid or does not describe a valid problem.
    """
    source = json_str_or_filepath
    if hasattr(source, "read"):
        text = source.read()
    elif isinstance(source, str) and source.lstrip().startswith("{"):
        text = source
    else:
        with open(source, encoding="utf-8") as file:
            text = file.read()

    def _reject_constant(name: str) -> None:
        raise OptimizationError(f"Invalid JSON constant: {name}")

    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as ex:
        raise OptimizationError(f"Invalid JSON: {ex}") from ex
    return problem_from_dict(data, cls)
