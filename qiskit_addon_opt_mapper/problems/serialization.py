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

Serialization (:mod:`qiskit_addon_opt_mapper.problems.serialization`)
=====================================================================

.. currentmodule:: qiskit_addon_opt_mapper.problems.serialization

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
(``"qiskit_opt_mapper.problem"``), ``version``, ``type`` (the class name, e.g.,
``"OptimizationProblem"`` or ``"MultiObjectiveProblem"``), ``name``, ``status`` (``"VALID"`` or
``"INFEASIBLE"``), ``metadata``, ``variables``, ``objectives``, ``linear_constraints``,
``quadratic_constraints`` and ``higher_order_constraints``.

* A variable is ``{"name", "vartype", "lowerbound", "upperbound"}``. Its index is its position.
  A bound is a number, or the string ``"inf"`` or ``"-inf"`` for an infinite bound.
* An objective is ``{"name", "sense", "constant", "linear", "quadratic", "higher_order"}``.
* A constraint is ``{"name", "sense", "rhs", ...}`` with ``linear`` for linear constraints,
  ``linear`` and ``quadratic`` for quadratic constraints, and all three parts for higher-order
  constraints.
* ``linear`` is ``{"representation", "terms": [[i, coeff], ...]}`` and ``quadratic`` is
  ``{"representation", "terms": [[i, j, coeff], ...]}`` with ``i <= j``. ``higher_order`` is
  ``{"<order>": [[[i, j, k, ...], coeff], ...]}``. Only nonzero coefficients are stored and
  variables are referenced by index. The indices of a term are in ascending order and a term
  appears at most once, otherwise reading the problem raises an
  :class:`~qiskit_addon_opt_mapper.OptimizationError`.
* Enumerations are stored by name, e.g., ``"BINARY"``, ``"LE"`` or ``"MAXIMIZE"``.
* ``metadata`` is any JSON object. Its keys, also those of nested objects, must be strings.

Functions
---------

.. autosummary::
   :toctree: ../stubs/
   :nosignatures:

   problem_to_dict
   problem_from_dict
   problem_to_json
   problem_from_json
   nonzero_terms

Constants
---------

The smallest key of ``higher_order`` is
:data:`~qiskit_addon_opt_mapper.problems.higher_order_expression.MIN_HIGHER_ORDER`, which this
module re-exports from ``qiskit_addon_opt_mapper.problems.higher_order_expression``.

.. autodata:: qiskit_addon_opt_mapper.problems.higher_order_expression.MIN_HIGHER_ORDER
"""

from __future__ import annotations

import io
import json
import math
import os
from collections.abc import Iterator
from enum import Enum
from inspect import isabstract
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

import numpy as np

from ..exceptions import OptimizationError
from .constraint import ConstraintSense
from .higher_order_constraint import HigherOrderConstraint
from .higher_order_expression import MIN_HIGHER_ORDER
from .linear_constraint import LinearConstraint
from .linear_expression import Representation
from .optimization_objective import ObjSense, OptimizationObjective
from .quadratic_constraint import QuadraticConstraint
from .variable import VarType

if TYPE_CHECKING:
    from .base_optimization_problem import BaseOptimizationProblem

__all__ = [
    "MIN_HIGHER_ORDER",
    "nonzero_terms",
    "problem_from_dict",
    "problem_from_json",
    "problem_to_dict",
    "problem_to_json",
]

FORMAT = "qiskit_opt_mapper.problem"
"""Value of the ``format`` field of a serialized problem."""

SCHEMA_VERSION = 1
"""Value of the ``version`` field written by this module."""

_NESTED_TERM_LENGTH = 2
"""A higher-order term is ``[[i, j, k, ...], coeff]``, i.e., a list of the indices and the coefficient."""

_T = TypeVar("_T", bound="BaseOptimizationProblem")
_E = TypeVar("_E", bound=Enum)
_V = TypeVar("_V")

_Element: TypeAlias = (
    OptimizationObjective | LinearConstraint | QuadraticConstraint | HigherOrderConstraint
)
"""An objective or a constraint, i.e., anything that has expressions."""


def nonzero_terms(element: _Element) -> dict[tuple[int, ...], float]:
    """Returns the nonzero coefficients of an objective or a constraint.

    The keys are tuples of variable indices, and their length tells the kind of term: one index
    for a linear term, two indices ``(i, j)`` with ``i <= j`` for a quadratic term, and
    three or more indices for a higher-order term. Zero coefficients and the storage
    :class:`~qiskit_addon_opt_mapper.problems.Representation` of the expressions do not show.

    A higher-order term can appear in two expressions, e.g., if ``higher_order`` was given as
    ``{3: {(0, 1, 2): 1.0}, 4: {(0, 1, 2): 2.0}}``, because the order of an expression is the length
    of its keys. Its coefficients are then added, as in the evaluation of the element.

    Args:
        element: The objective or constraint.

    Returns:
        The nonzero coefficients by variable indices.
    """
    terms: dict[tuple[int, ...], float] = {
        (int(i),): v for i, v in element.linear.to_dict().items() if v != 0
    }
    if isinstance(element, QuadraticConstraint | HigherOrderConstraint | OptimizationObjective):
        for (i, j), v in element.quadratic.to_dict().items():
            if v != 0:
                terms[int(i), int(j)] = v
    if isinstance(element, HigherOrderConstraint | OptimizationObjective):
        higher_order: dict[tuple[int, ...], float] = {}
        for expr in element.higher_order.values():
            for key, v in expr.to_dict().items():
                index = tuple(int(i) for i in key)
                higher_order[index] = higher_order.get(index, 0.0) + v
        # Zeros are dropped after adding, because coefficients can cancel out.
        terms.update((key, v) for key, v in higher_order.items() if v != 0)
    return terms


# --------------------------------------------------------------------------- encoding


def _short_repr(value: object, limit: int = 80) -> str:
    """Returns ``repr(value)``, shortened to ``limit`` characters, e.g., for huge integers."""
    try:
        text = repr(value)
    except ValueError:
        # ``repr`` of an int with more digits than ``sys.get_int_max_str_digits()`` raises.
        return f"<{type(value).__name__} that is too large to print>"
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def _num(value: object, what: str) -> int | float:
    """Returns ``value`` as a plain ``int`` or ``float`` that is finite as a float.

    The problems store numbers as floats, so an integer that is too large for a float is rejected
    like an infinite float. A one-element array, e.g., the result of ``np.sum``, counts as its
    element.
    """
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
        raise OptimizationError(f"{what} must be a number, got {_short_repr(value)}")
    out = int(value) if isinstance(value, int | np.integer) else float(value)
    try:
        finite = math.isfinite(float(out))
    except OverflowError:
        finite = False
    if not finite:
        raise OptimizationError(f"{what} must be finite, got {_short_repr(value)}")
    return out


_INFINITE_BOUNDS = {math.inf: "inf", -math.inf: "-inf"}
"""The strings that stand for infinite variable bounds, which JSON numbers cannot hold."""


def _encode_bound(value: object, what: str) -> int | float | str:
    """Returns a variable bound as a finite number, or as ``"inf"`` or ``"-inf"``."""
    # Only floats can be infinite.
    if isinstance(value, float | np.floating) and math.isinf(value):
        return _INFINITE_BOUNDS[float(value)]
    return _num(value, what)


def _check_metadata_keys(value: object, path: str = "metadata") -> None:
    """Raises if a dictionary in ``value`` has a key that is not a string.

    ``json.dumps`` would silently turn such keys into strings, so the metadata would not come back
    as it was.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise OptimizationError(
                    f"The problem metadata is not JSON-serializable: {path} has the key {key!r}, "
                    "but keys must be strings"
                )
            _check_metadata_keys(item, f"{path}[{key!r}]")
    elif isinstance(value, list | tuple):
        for k, item in enumerate(value):
            _check_metadata_keys(item, f"{path}[{k}]")


def _validated_metadata(metadata: object) -> dict[str, object]:
    """Returns a JSON-normalized copy of ``metadata``, raising if it is not JSON-like.

    Both writing and reading check the metadata like this, so that a problem read from a
    dictionary can be written again.
    """
    try:
        # Round trip through json to validate and to normalize (e.g., tuples become lists). This
        # also rejects circular references, before the key check below walks the metadata.
        copied = json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as ex:
        raise OptimizationError(f"The problem metadata is not JSON-serializable: {ex}") from ex
    _check_metadata_keys(metadata)
    if not isinstance(copied, dict):
        raise OptimizationError(f"The problem metadata must be an object, got {type(metadata)}")
    return copied


def _encode_expressions(element: _Element) -> dict[str, object]:
    """Encodes the expressions of an objective or constraint, using :func:`nonzero_terms`.

    Only the parts that the element has are written:

    * a linear constraint: ``linear``,
    * a quadratic constraint: ``linear`` and ``quadratic``,
    * a higher-order constraint or an objective: ``linear``, ``quadratic`` and ``higher_order``.

    Zero coefficients are left out, so the output does not depend on how the coefficients are
    stored.
    """
    # Sorted by arity first, so that the terms of each expression come out in a stable order.
    terms = sorted(nonzero_terms(element).items(), key=lambda item: (len(item[0]), item[0]))

    def coefficient(value: float, arity: int) -> int | float:
        kind = {1: "linear", 2: "quadratic"}.get(arity, "higher-order")
        return _num(value, f"{kind} coefficient")

    out: dict[str, object] = {
        "linear": {
            "representation": element.linear.representation.value,
            "terms": [[*key, coefficient(v, 1)] for key, v in terms if len(key) == 1],
        }
    }
    if isinstance(element, QuadraticConstraint | HigherOrderConstraint | OptimizationObjective):
        # The quadratic expression keeps the representation that was requested, which is ``None``
        # if none was, so that an unspecified representation stays unspecified after a round trip.
        # The linear expression always has an actual representation.
        requested = element.quadratic._requested_representation
        out["quadratic"] = {
            "representation": None if requested is None else requested.value,
            "terms": [[*key, coefficient(v, 2)] for key, v in terms if len(key) == 2],
        }
    if isinstance(element, HigherOrderConstraint | OptimizationObjective):
        higher_order: dict[str, list[object]] = {}
        for key, v in terms:
            if len(key) >= 3:
                higher_order.setdefault(str(len(key)), []).append([list(key), coefficient(v, 3)])
        out["higher_order"] = higher_order
    return out


def _encode_objective(obj: OptimizationObjective) -> dict[str, object]:
    """Encodes an objective: its name, sense and constant, followed by its expressions."""
    return {
        "name": obj.name,
        "sense": obj.sense.name,
        "constant": _num(obj.constant, "objective constant"),
        **_encode_expressions(obj),
    }


def _encode_constraint(
    con: LinearConstraint | QuadraticConstraint | HigherOrderConstraint,
) -> dict[str, object]:
    """Encodes a constraint: its name, sense and right-hand side, followed by its expressions."""
    return {
        "name": con.name,
        "sense": con.sense.name,
        "rhs": _num(con.rhs, "constraint rhs"),
        **_encode_expressions(con),
    }


def problem_to_dict(problem: BaseOptimizationProblem) -> dict[str, object]:
    """Serializes ``problem`` into a JSON-compatible dictionary.

    Args:
        problem: The problem to serialize.

    Returns:
        A dictionary that follows schema version 1.

    Raises:
        OptimizationError: If a number other than a variable bound is not finite, or if the
            metadata is not JSON-serializable, including if it has keys that are not strings.
    """
    metadata = _validated_metadata(problem.metadata)
    return {
        "format": FORMAT,
        "version": SCHEMA_VERSION,
        "type": type(problem).__name__,
        "name": problem.name,
        "status": problem.status.name,
        "metadata": metadata,
        "variables": [
            {
                "name": var.name,
                "vartype": var.vartype.name,
                "lowerbound": _encode_bound(var.lowerbound, f"lower bound of {var.name}"),
                "upperbound": _encode_bound(var.upperbound, f"upper bound of {var.name}"),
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


def _field(data: object, key: str, where: str) -> object:
    """Returns ``data[key]``, checking that ``data`` is an object that has the field."""
    if not isinstance(data, dict):
        raise OptimizationError(f"{where} must be an object, got {type(data).__name__}")
    if key not in data:
        raise OptimizationError(f"{where} is missing the required field '{key}'")
    return data[key]


def _get(data: object, key: str, kind: type[_V], where: str) -> _V:
    """Returns ``data[key]``, checking that it exists and has type ``kind``."""
    value = _field(data, key, where)
    if isinstance(value, bool) or not isinstance(value, kind):
        raise OptimizationError(f"Field '{key}' of {where} has an invalid type")
    return value


def _get_name(data: object, where: str) -> str:
    """Returns the nonempty name ``data["name"]`` of a variable or a constraint.

    The problem would replace an empty name by a generated one, so the input is rejected instead.
    """
    name = _get(data, "name", str, where)
    if not name:
        raise OptimizationError(f"The name of {where} must not be empty")
    return name


def _get_number(data: object, key: str, where: str) -> int | float:
    """Returns the finite number ``data[key]``."""
    return _num(_field(data, key, where), f"Field '{key}' of {where}")


def _get_bound(data: object, key: str, where: str) -> int | float:
    """Returns the variable bound ``data[key]``, a finite number or ``"inf"`` or ``"-inf"``."""
    value = _field(data, key, where)
    for bound, text in _INFINITE_BOUNDS.items():
        if value == text:
            return bound
    return _num(value, f"Field '{key}' of {where}")


def _enum(enum_cls: type[_E], data: object, key: str, where: str) -> _E:
    name = _get(data, key, str, where)
    try:
        return enum_cls[name]
    except KeyError as ex:
        raise OptimizationError(f"Invalid {key} '{name}' in {where}") from ex


def _in_range(i: object, n: int, where: str) -> int:
    if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n:
        raise OptimizationError(f"Invalid variable index {i!r} in {where}")
    return i


def _decode_representation(data: object, where: str) -> Representation:
    value = _field(data, "representation", where)
    try:
        return Representation(value)
    except ValueError as ex:
        raise OptimizationError(f"Invalid representation {value!r} in {where}") from ex


def _split_term(term: object, arity: int, nested: bool, where: str) -> tuple[list, object]:
    """Splits a term into its variable indices and its coefficient, checking only the shape.

    A flat term is ``[i, j, ..., coeff]`` and a nested term is ``[[i, j, ...], coeff]``.
    """
    if isinstance(term, list):
        if nested and len(term) == _NESTED_TERM_LENGTH and isinstance(term[0], list):
            return term[0], term[1]
        if not nested and len(term) == arity + 1:
            return term[:arity], term[arity]
    raise OptimizationError(f"Invalid term {term!r} in {where}")


def _decode_terms(
    terms: list, arity: int, nested: bool, n: int, where: str
) -> dict[tuple[int, ...], int | float]:
    """Decodes the terms of one expression, which all have ``arity`` variable indices.

    The indices of a term must be in ascending order, as written by the encoder, and a term must
    not appear twice, because it is not clear whether the coefficients should be added.
    """
    coeffs: dict[tuple[int, ...], int | float] = {}
    for term in terms:
        indices, value = _split_term(term, arity, nested, where)
        key = tuple(_in_range(i, n, where) for i in indices)
        if len(key) != arity:
            raise OptimizationError(f"Term {term!r} does not have order {arity} in {where}")
        if list(key) != sorted(key):
            raise OptimizationError(f"The indices of term {term!r} are not sorted in {where}")
        if key in coeffs:
            raise OptimizationError(f"Duplicate term {term!r} in {where}")
        coeffs[key] = _num(value, f"coefficient in {where}")
    return coeffs


def _decode_higher_order(
    data: dict, n: int, where: str
) -> dict[int, dict[tuple[int, ...], int | float]]:
    out: dict[int, dict[tuple[int, ...], int | float]] = {}
    for order_str, terms in data.items():
        try:
            order = int(order_str)
        except (TypeError, ValueError) as ex:
            raise OptimizationError(f"Invalid higher-order key '{order_str}' in {where}") from ex
        # The key must be the canonical form of the order, so that "3" and "03" cannot clash.
        if str(order) != order_str or order < MIN_HIGHER_ORDER or not isinstance(terms, list):
            raise OptimizationError(f"Invalid higher-order entry '{order_str}' in {where}")
        coeffs = _decode_terms(terms, order, True, n, where)
        if coeffs:
            out[order] = coeffs
    return out


def _decode_expressions(data: dict, n: int, where: str, kind: str) -> dict[str, Any]:
    """Decodes the expression parts; ``kind`` is ``linear``, ``quadratic`` or ``higher_order``.

    The result holds the keyword arguments of the problem methods that create the objective or
    constraint, which differ per kind, hence the ``Any``.
    """
    linear = _get(data, "linear", dict, where)
    linear_where = f"{where}.linear"
    terms = _decode_terms(_get(linear, "terms", list, linear_where), 1, False, n, linear_where)
    out: dict[str, object] = {
        "linear": {key[0]: value for key, value in terms.items()},
        "linear_representation": _decode_representation(linear, linear_where),
    }
    if kind in ("quadratic", "higher_order"):
        quadratic = _get(data, "quadratic", dict, where)
        quadratic_where = f"{where}.quadratic"
        out["quadratic"] = _decode_terms(
            _get(quadratic, "terms", list, quadratic_where), 2, False, n, quadratic_where
        )
        # ``None`` stays ``None``, i.e., the representation was left unspecified.
        out["quadratic_representation"] = (
            None
            if _field(quadratic, "representation", quadratic_where) is None
            else _decode_representation(quadratic, quadratic_where)
        )
    if kind == "higher_order":
        out["higher_order"] = _decode_higher_order(
            _get(data, "higher_order", dict, where), n, f"{where}.higher_order"
        )
    return out


def _decode_variables(problem: BaseOptimizationProblem, variables: list) -> None:
    for k, var in enumerate(variables):
        where = f"variables[{k}]"
        problem._add_variable(
            _get_bound(var, "lowerbound", where),
            _get_bound(var, "upperbound", where),
            _enum(VarType, var, "vartype", where),
            _get_name(var, where),
            internal=True,
        )


def _decode_objectives(problem: BaseOptimizationProblem, objectives: list, n: int) -> None:
    if not problem.is_multi_objective and len(objectives) != 1:
        raise OptimizationError("An OptimizationProblem must have exactly one objective")
    for k, obj in enumerate(objectives):
        where = f"objectives[{k}]"
        parts = _decode_expressions(obj, n, where, "higher_order")
        name = _get(obj, "name", str, where)
        # A multi-objective problem would replace an empty name by a generated one, like
        # variables and constraints do, so it is rejected. A single objective may be unnamed.
        if problem.is_multi_objective and not name:
            raise OptimizationError(f"The name of {where} must not be empty")
        # ``_append_or_set_objective_from_parts`` does not check names, see its docstring.
        problem._check_name(name, "Objective")
        problem._append_or_set_objective_from_parts(
            _enum(ObjSense, obj, "sense", where),
            constant=_get_number(obj, "constant", where),
            name=name,
            **parts,
        )


def _decode_constraints(problem: BaseOptimizationProblem, data: dict[str, object], n: int) -> None:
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
                rhs=_get_number(con, "rhs", where),
                name=_get_name(con, where),
                **parts,
            )


def _concrete_subclasses(cls: type[_T]) -> Iterator[type[_T]]:
    """Yields the concrete classes derived from ``cls``, directly or indirectly."""
    for sub in cls.__subclasses__():
        if not isabstract(sub):
            yield sub
        yield from _concrete_subclasses(sub)


def problem_from_dict(data: dict[str, object], cls: type[_T]) -> _T:
    """Reconstructs a problem from a dictionary created by :func:`problem_to_dict`.

    Args:
        data: The serialized problem.
        cls: The class to instantiate. If it is abstract, e.g.,
            :class:`~qiskit_addon_opt_mapper.BaseOptimizationProblem`, the class is chosen among
            its subclasses by the ``type`` field of ``data``, which must name exactly one of
            them. Otherwise, ``type`` must be the name of ``cls``.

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
    if isabstract(cls):
        # A set, because a class that derives from two subclasses is found twice.
        candidates = {sub for sub in _concrete_subclasses(cls) if sub.__name__ == type_name}
        if not candidates:
            raise OptimizationError(f"Unknown problem type: {type_name!r}")
        if len(candidates) > 1:
            names = ", ".join(sorted(f"{sub.__module__}.{sub.__qualname__}" for sub in candidates))
            raise OptimizationError(
                f"The problem type {type_name!r} is ambiguous, it is the name of several classes "
                f"({names}). Call from_dict or from_json on the class to create instead."
            )
        (cls,) = candidates
    elif cls.__name__ != type_name:
        raise OptimizationError(f"Cannot create a {cls.__name__} from a {type_name}")

    problem = cls(name=_get(data, "name", str, "problem"))
    status = _enum(cls.Status, data, "status", "problem")
    metadata = _get(data, "metadata", dict, "problem")
    variables = _get(data, "variables", list, "problem")

    _decode_variables(problem, variables)
    n = len(variables)
    _decode_objectives(problem, _get(data, "objectives", list, "problem"), n)
    _decode_constraints(problem, data, n)
    problem._status = status
    # A validated copy, so that the problem does not share the metadata with ``data``.
    problem.metadata = _validated_metadata(metadata)
    return problem


# --------------------------------------------------------------------------- JSON


def problem_to_json(
    problem: BaseOptimizationProblem,
    filepath_or_buffer: str | os.PathLike | io.TextIOBase | None = None,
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
    if isinstance(filepath_or_buffer, str | os.PathLike):
        Path(filepath_or_buffer).write_text(text, encoding="utf-8")
    else:
        filepath_or_buffer.write(text)
    return None


def problem_from_json(json_str_or_filepath: str | os.PathLike | io.TextIOBase, cls: type[_T]) -> _T:
    """Reconstructs a problem from JSON.

    Args:
        json_str_or_filepath: A JSON string, a path to a JSON file, or a readable text file
            object. A string is read as JSON if its first non-blank character is ``{``, and as a
            path otherwise. To read a file, prefer passing a :class:`pathlib.Path`, which is
            always read as a path, even if its name starts with ``{``.
        cls: The class to instantiate; see :func:`problem_from_dict`.

    Returns:
        The reconstructed problem.

    Raises:
        OptimizationError: If the JSON is invalid, the file cannot be read, or the JSON does not
            describe a valid problem.
    """
    source = json_str_or_filepath
    # A UTF-8 byte order mark, as some editors write it, is not part of the JSON text.
    if isinstance(source, str) and source.lstrip("\ufeff").lstrip().startswith("{"):
        text = source
    elif isinstance(source, str | os.PathLike):
        try:
            # ``utf-8-sig`` reads UTF-8 and drops a byte order mark.
            text = Path(source).read_text(encoding="utf-8-sig")
        except (OSError, ValueError) as ex:
            # ``ValueError`` covers undecodable files and paths with a null character.
            raise OptimizationError(
                f"Cannot read the problem from {str(source)[:80]!r}: a string is read as JSON "
                f"only if it starts with '{{', otherwise it is taken as a file path ({ex})"
            ) from ex
    else:
        try:
            text = source.read()
        except (OSError, ValueError, AttributeError, TypeError) as ex:
            # ``ValueError`` covers undecodable and closed files, and ``AttributeError`` objects
            # that are not readable files.
            raise OptimizationError(f"Cannot read the problem from the file object: {ex}") from ex
        if not isinstance(text, str):
            raise OptimizationError(
                f"The file object must be opened in text mode, it returned {type(text).__name__}"
            )
    text = text.lstrip("\ufeff")

    def _reject_constant(name: str) -> None:
        raise OptimizationError(f"Invalid JSON constant: {name}")

    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as ex:
        # ``ValueError`` covers ``json.JSONDecodeError`` and integers with more digits than
        # Python converts, and ``RecursionError`` too deeply nested input.
        raise OptimizationError(f"Invalid JSON: {ex}") from ex
    return problem_from_dict(data, cls)
