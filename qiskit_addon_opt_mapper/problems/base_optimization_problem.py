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

"""Base Optimization Problem."""

import copy
import io
import logging
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from enum import Enum
from math import isclose
from numbers import Real
from typing import TypeAlias, TypeVar, cast
from warnings import warn

import numpy as np
from numpy import ndarray
from scipy.sparse import spmatrix

from ..exceptions import OptimizationError
from ..infinity import INFINITY
from .constraint import Constraint, ConstraintSense
from .higher_order_constraint import HigherOrderConstraint
from .linear_constraint import LinearConstraint
from .linear_expression import Representation
from .optimization_objective import ObjSense, OptimizationObjective
from .optimization_problem_element import OptimizationProblemElement
from .quadratic_constraint import QuadraticConstraint
from .serialization import (
    nonzero_terms,
    problem_from_dict,
    problem_from_json,
    problem_to_dict,
    problem_to_json,
)
from .variable import Variable, VarType

logger = logging.getLogger(__name__)

# Absolute tolerance used when checking feasibility, so that small numerical
# roundoff errors (e.g. from a solver) are not reported as violations. A pure
# relative tolerance is not enough here since bounds/right-hand-sides of zero
# are common in optimization formulations, and `rel_tol * 0.0 == 0.0`.
_FEASIBILITY_ABS_TOL = 1e-9


def _isclose_with_abs_tol(a: float, b: float) -> bool:
    """`math.isclose` with a non-zero default `abs_tol` for feasibility checks."""
    return isclose(a, b, abs_tol=_FEASIBILITY_ABS_TOL)


_NAN = float("nan")
"""The NaN that stands for every NaN in a hash, because Python hashes each NaN object by identity."""


def _plain_number(value: object) -> object:
    """Returns a numpy scalar or a one-element array, e.g., ``np.sum(...)``, as a Python number.

    Constraints keep their right-hand side as given, so ``_content`` turns it, the constants and
    the bounds into plain numbers before ``==``, :meth:`~BaseOptimizationProblem.isclose` and
    :meth:`~BaseOptimizationProblem.hash_problem_data` see them. Other values are returned as is.
    """
    if (isinstance(value, ndarray) and value.size == 1) or isinstance(value, np.generic):
        return value.item()
    return value


def _freeze(content: object) -> object:
    """Turns the nested tuples and dictionaries of ``_content`` into a hashable value.

    Every NaN becomes the same object, so that the hash of an unchanged problem does not change.
    """
    if isinstance(content, dict):
        return frozenset((key, _freeze(value)) for key, value in content.items())
    if isinstance(content, tuple):
        return tuple(_freeze(item) for item in content)
    if isinstance(content, Real) and content != content:  # pylint: disable=comparison-with-itself
        return _NAN
    return content


def _copy_metadata(metadata: dict[str, object], memo: dict[int, object] | None = None) -> dict:
    """Returns a deep copy of ``metadata``, or a shallow one if it cannot be deep-copied.

    ``memo`` is the memo of an enclosing :func:`copy.deepcopy`. It is updated only if the deep
    copy succeeds, so that it does not keep partial copies.
    """
    scratch = dict(memo) if memo is not None else {}
    try:
        copied = copy.deepcopy(metadata, scratch)
    except Exception:  # pylint: disable=broad-exception-caught
        # ``deepcopy`` can call arbitrary ``__deepcopy__`` and ``__reduce__`` methods, so any
        # exception means the same: the metadata cannot be deep-copied, e.g., it holds a lock.
        return dict(metadata)
    if memo is not None:
        # ``deepcopy`` keeps the copied objects alive in a list stored under the id of its memo.
        # That entry must not move into ``memo`` under the id of ``scratch``, which Python reuses
        # once ``scratch`` is gone, so its objects go to the list of ``memo`` instead.
        keep_alive = scratch.pop(id(scratch), [])
        memo.update(scratch)
        if keep_alive:
            memo.setdefault(id(memo), []).extend(keep_alive)  # type: ignore[attr-defined]
    return copied


def _content_close(x: object, y: object, rel_tol: float, abs_tol: float) -> bool:
    """Compares two ``_content`` values: numbers by tolerance and everything else exactly.

    A key that is missing from one of two dictionaries counts as a zero coefficient.
    """
    if isinstance(x, dict) and isinstance(y, dict):
        return all(
            _content_close(x.get(key, 0.0), y.get(key, 0.0), rel_tol, abs_tol)
            for key in x.keys() | y.keys()
        )
    if isinstance(x, tuple) and isinstance(y, tuple):
        return len(x) == len(y) and all(
            _content_close(a, b, rel_tol, abs_tol) for a, b in zip(x, y, strict=True)
        )
    if isinstance(x, Real) and isinstance(y, Real):
        return isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)
    return bool(x == y)


CoeffLike = ndarray | dict[tuple[int | str, ...], float] | list
LinearCoeffLike: TypeAlias = ndarray | spmatrix | list[float] | dict[int | str, float]
QuadraticCoeffLike: TypeAlias = (
    ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
)
HigherOrderCoeffLike: TypeAlias = dict[int, CoeffLike]

_T = TypeVar("_T", bound="BaseOptimizationProblem")


class OptimizationProblemStatus(Enum):
    """Status of OptimizationProblem."""

    VALID = 0
    INFEASIBLE = 1


class BaseOptimizationProblem(ABC):
    """Abstract base class of optimization problem representations.

    It holds the variables, the constraints and the name of a problem, i.e., everything that does
    not depend on the objective function(s). Concrete subclasses decide how objectives are stored
    and exposed; :class:`~qiskit_addon_opt_mapper.OptimizationProblem` holds a single objective.

    This representation supports inequality and equality constraints,
    as well as continuous, binary, integer, and spin variables.

    Subclasses must implement six hooks: ``_reset_objectives`` (called by ``__init__`` and
    ``clear``, before any subclass ``__init__`` code runs), ``is_multi_objective``,
    ``iter_objectives``, ``_objectives_repr``, ``_objectives_str`` and
    ``_append_or_set_objective_from_parts``. Objective state must be stored in instance attributes,
    because ``_copy_from`` copies every attribute of the source problem. ``__init__`` of a
    subclass must accept ``name`` as its only required argument, because ``_new_empty`` calls it.
    """

    Status = OptimizationProblemStatus

    def __init__(self, name: str = "") -> None:
        """Init method.

        Args:
            name: The name of the optimization problem.
        """
        if not name.isprintable():
            warn("Problem name is not printable", stacklevel=2)
        self._name = ""
        self.name = name
        self._status = BaseOptimizationProblem.Status.VALID
        self._metadata: dict[str, object] = {}

        self._variables: list[Variable] = []
        self._variables_index: dict[str, int] = {}

        self._linear_constraints: list[LinearConstraint] = []
        self._linear_constraints_index: dict[str, int] = {}

        self._quadratic_constraints: list[QuadraticConstraint] = []
        self._quadratic_constraints_index: dict[str, int] = {}

        self._higher_order_constraints: list[HigherOrderConstraint] = []
        self._higher_order_constraints_index: dict[str, int] = {}

        self._reset_objectives()

    def __repr__(self) -> str:
        """Repr. for BaseOptimizationProblem."""
        num_constraints = (
            self.get_num_linear_constraints()
            + self.get_num_quadratic_constraints()
            + self.get_num_higher_order_constraints()
        )
        return (
            f"<{self.__class__.__name__}: "
            f"{self._objectives_repr()}, "
            f"{self.get_num_vars()} variables, "
            f"{num_constraints} constraints, "
            f"'{self._name}'>"
        )

    def __str__(self) -> str:
        """Str. for BaseOptimizationProblem."""
        num_constraints = (
            self.get_num_linear_constraints()
            + self.get_num_quadratic_constraints()
            + self.get_num_higher_order_constraints()
        )
        return (
            f"{self._objectives_str()} "
            f"({self.get_num_vars()} variables, "
            f"{num_constraints} constraints, "
            f"'{self._name}')"
        )

    def clear(self) -> None:
        """Clears the optimization problem.

        i.e., deletes all variables, constraints, the
        objective function as well as the name and the :attr:`metadata`, and resets the status.
        """
        self._name = ""
        self._status = BaseOptimizationProblem.Status.VALID
        self._metadata = {}

        self._variables.clear()
        self._variables_index.clear()

        self._linear_constraints.clear()
        self._linear_constraints_index.clear()

        self._quadratic_constraints.clear()
        self._quadratic_constraints_index.clear()

        self._higher_order_constraints.clear()
        self._higher_order_constraints_index.clear()

        self._reset_objectives()

    @abstractmethod
    def _reset_objectives(self) -> None:
        """Resets the objective(s) of this problem to their initial, empty state.

        It is called by :meth:`__init__` and by :meth:`clear`.
        """

    @property
    @abstractmethod
    def is_multi_objective(self) -> bool:
        """Whether this problem holds a collection of objectives or a single one.

        Returns:
            ``True`` if the problem holds a collection of objectives, ``False`` if it holds a
            single objective.
        """

    @abstractmethod
    def iter_objectives(self) -> Iterator[OptimizationObjective]:
        """Iterates over the objectives of this problem in objective order.

        Returns:
            An iterator over the objectives of this problem.
        """

    @abstractmethod
    def _objectives_repr(self) -> str:
        """Renders the objective fragment of :meth:`__repr__`.

        Returns:
            A short, bounded string describing the objective(s).
        """

    @abstractmethod
    def _objectives_str(self) -> str:
        """Renders the objective fragment of :meth:`__str__`.

        Returns:
            A string describing the objective(s).
        """

    @abstractmethod
    def _append_or_set_objective_from_parts(
        self,
        sense: ObjSense,
        *,
        constant: float = 0.0,
        linear: LinearCoeffLike | None = None,
        quadratic: QuadraticCoeffLike | None = None,
        higher_order: HigherOrderCoeffLike | None = None,
        name: str = "",
        linear_representation: Representation = Representation.DENSE,
        quadratic_representation: Representation | None = None,
    ) -> None:
        """Adds or sets an objective from its already-assembled parts.

        A subclass with a single objective replaces it, while a subclass with several objectives
        appends to them. ``OptimizationProblem`` does not check ``name``: callers that receive the
        name from a user, such as ``minimize``, check it first. Callers that copy an objective that
        was already checked, such as the converters, call this method directly so that the warning
        for a non-printable name is not repeated. ``MultiObjectiveProblem`` behaves the same way.

        Args:
            sense: The sense of the objective.
            constant: The constant part of the objective function.
            linear: The coefficients of the linear part.
            quadratic: The coefficients of the quadratic part.
            higher_order: A dictionary of ``{order: coeffs}`` for the higher-order part.
            name: The name of the objective. The default empty string leaves it unnamed.
            linear_representation: The internal storage representation of ``linear``.
            quadratic_representation: The internal storage representation of ``quadratic``. If
                not given, the default of :class:`QuadraticExpression` applies.
        """

    def __eq__(self, other: object) -> bool:
        """Compares two problems by value, exactly.

        Two problems are equal if they have the same class, name, status, variables, objectives
        and constraints, with identical numbers. The :attr:`metadata` and the internal storage
        :class:`~qiskit_addon_opt_mapper.problems.Representation` are ignored. Use
        :meth:`isclose` to compare up to a numerical tolerance.

        NaN does not equal NaN, so a problem that contains NaN equals itself, but whether it equals
        a copy of itself is unspecified.
        """
        if not isinstance(other, BaseOptimizationProblem):
            return NotImplemented
        # ``self is other`` keeps ``==`` reflexive for problems that contain NaN.
        return self is other or self._content() == other._content()

    # Problems are mutable and compare by value, so they are not hashable. Use
    # :meth:`hash_problem_data` to key a dictionary by the content of a problem.
    __hash__ = None  # type: ignore[assignment]

    def hash_problem_data(self) -> int:
        """Returns a hash of the class, name, status, variables, objectives and constraints.

        Problems are mutable, so they are not hashable and cannot be members of a set or keys of a
        dictionary. Use this hash instead, e.g., as a key that stands for the current content of a
        problem. It is consistent with :meth:`__eq__`: equal problems have equal hashes, so it
        ignores the :attr:`metadata`, the storage
        :class:`~qiskit_addon_opt_mapper.problems.Representation` and zero coefficients.

        The hash changes when the problem is modified. Like :func:`hash` of a string, it is not
        stable across Python processes, so do not store it. Computing it costs time linear in the
        size of the problem.

        Returns:
            The hash of the content of the problem.
        """
        return hash(_freeze(self._content()))

    def _content(self) -> tuple:
        """Returns what ``==``, :meth:`hash_problem_data` and :meth:`isclose` compare.

        The content is the class, name, status, variables, objectives and constraints. Objectives
        and constraints hold their nonzero coefficients as a dictionary, see
        :func:`~qiskit_addon_opt_mapper.problems.serialization.nonzero_terms`, so a missing
        coefficient equals a zero one and the storage representation does not show. Bounds,
        constants and right-hand sides are plain numbers, see :func:`_plain_number`. The metadata
        is not part of it.
        """
        num = _plain_number
        return (
            type(self),
            self.name,
            self.status,
            tuple(
                (v.name, v.vartype, num(v.lowerbound), num(v.upperbound)) for v in self.variables
            ),
            tuple(
                (o.name, o.sense, num(o.constant), nonzero_terms(o)) for o in self.iter_objectives()
            ),
            *(
                tuple((c.name, c.sense, num(c.rhs), nonzero_terms(c)) for c in constraints)
                for constraints in (
                    self.linear_constraints,
                    self.quadratic_constraints,
                    self.higher_order_constraints,
                )
            ),
        )

    def isclose(
        self, other: "BaseOptimizationProblem", rel_tol: float = 1e-7, abs_tol: float = 1e-7
    ) -> bool:
        """Checks whether this problem equals ``other`` up to a numerical tolerance.

        Everything that :meth:`__eq__` compares is compared here, but numbers (coefficients,
        constants, bounds and right-hand sides) ``x`` and ``y`` are considered equal if
        ``|x - y| <= max(rel_tol * max(|x|, |y|), abs_tol)``, as in :func:`math.isclose`. A
        coefficient that is missing from one problem counts as zero. Names, senses and types must
        match exactly. The :attr:`metadata` and the internal storage
        :class:`~qiskit_addon_opt_mapper.problems.Representation` are ignored.

        Args:
            other: The problem to compare with.
            rel_tol: The relative tolerance.
            abs_tol: The absolute tolerance.

        Returns:
            ``True`` if the problems are equal up to the tolerance, ``False`` otherwise,
            including if ``other`` is not a problem of the same class.
        """
        if not isinstance(other, BaseOptimizationProblem):
            return False
        # As in ``__eq__``, a problem is close to itself even if it contains NaN.
        if self is other:
            return True
        return _content_close(self._content(), other._content(), rel_tol, abs_tol)

    def to_dict(self) -> dict[str, object]:
        """Serializes this problem into a JSON-compatible dictionary.

        The dictionary contains the problem type, name, status, metadata, variables,
        objectives and all constraints. See :mod:`qiskit_addon_opt_mapper.problems.serialization`
        for the schema.

        Returns:
            A dictionary from which :meth:`from_dict` rebuilds an equal problem.

        Raises:
            OptimizationError: if a number other than a variable bound is not finite, or the
                metadata is not JSON-serializable or has keys that are not strings.
        """
        return problem_to_dict(self)

    @classmethod
    def from_dict(cls: type[_T], data: dict[str, object]) -> _T:
        """Rebuilds a problem from a dictionary created by :meth:`to_dict`.

        Called on :class:`BaseOptimizationProblem`, the class is chosen from the ``type`` field
        of ``data``. Called on a concrete class, the ``type`` field must match it.

        Args:
            data: The serialized problem.

        Returns:
            The reconstructed problem.

        Raises:
            OptimizationError: if ``data`` is malformed, has an unsupported format or version,
                or does not describe a problem of this class.
        """
        return problem_from_dict(data, cls)

    def to_json(
        self, filepath_or_buffer: str | os.PathLike | io.TextIOBase | None = None
    ) -> str | None:
        """Serializes this problem to JSON.

        Args:
            filepath_or_buffer: A file path or a writable text file object. If ``None``, the
                JSON string is returned.

        Returns:
            The JSON string if ``filepath_or_buffer`` is ``None``, otherwise ``None``.

        Raises:
            OptimizationError: if a number other than a variable bound is not finite, or the
                metadata is not JSON-serializable or has keys that are not strings.
        """
        return problem_to_json(self, filepath_or_buffer)

    @classmethod
    def from_json(cls: type[_T], json_str_or_filepath: str | os.PathLike | io.TextIOBase) -> _T:
        """Rebuilds a problem from JSON created by :meth:`to_json`.

        Args:
            json_str_or_filepath: A JSON string, a path to a JSON file, or a readable text file
                object. A string is read as JSON if its first non-blank character is ``{``, and
                as a path otherwise. To read a file, prefer passing a :class:`pathlib.Path`,
                which is always read as a path, even if its name starts with ``{``.

        Returns:
            The reconstructed problem.

        Raises:
            OptimizationError: if the JSON is invalid, the file cannot be read, or the JSON does
                not describe a problem of this class.
        """
        return problem_from_json(json_str_or_filepath, cls)

    def _new_empty(self: _T) -> _T:
        """Creates an empty problem of the same class, with the same name and metadata.

        Converters build their output from this problem, so the metadata carries over to it. The
        new problem holds a deep copy of the metadata, so that changing it does not change the
        metadata of this problem. If the metadata holds objects that cannot be deep-copied, e.g.,
        a lock, the new problem holds a shallow copy, which shares those objects.

        Returns:
            A new problem without variables, constraints and objectives.
        """
        problem = type(self)(name=self.name)
        problem.metadata = _copy_metadata(self.metadata)
        return problem

    def __deepcopy__(self: _T, memo: dict[int, object]) -> _T:
        """Returns a deep copy of this problem.

        The metadata is copied like in :meth:`_new_empty`: deeply, or shallowly if it holds objects
        that cannot be deep-copied, e.g., a lock. Many converters deep-copy their input, so this
        keeps them working with any metadata.

        Args:
            memo: The memo of :func:`copy.deepcopy`.

        Returns:
            The copy.
        """
        cls = type(self)
        problem = cls.__new__(cls)
        # Registered first, because the variables and constraints refer back to the problem.
        memo[id(self)] = problem
        for key, value in self.__dict__.items():
            if key == "_metadata":
                setattr(problem, key, _copy_metadata(value, memo))
            else:
                setattr(problem, key, copy.deepcopy(value, memo))
        return problem

    @property
    def name(self) -> str:
        """Returns the name of the optimization problem.

        Returns:
            The name of the optimization problem.
        """
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        """Sets the name of the optimization problem.

        Args:
            name: The name of the optimization problem.
        """
        self._check_name(name, "Problem")
        self._name = name

    @property
    def metadata(self) -> dict[str, object]:
        """Free-form metadata attached to the problem.

        It is meant for plain, JSON-like data: dictionaries with string keys, lists, strings,
        numbers, booleans and ``None``. Other objects can be stored, but they cannot be
        serialized, and copies of the problem may share them or copy them in full, e.g., if they
        refer to the problem itself.

        It is stored and restored by :meth:`to_dict` and :meth:`to_json`, so it must be
        JSON-serializable at that point, with strings as keys. It does not take part in ``==``,
        :meth:`isclose` or :meth:`hash_problem_data`. Converters and
        :meth:`substitute_variables` copy it into the problem they create, deeply if possible.
        A converter that has nothing to change may return its input problem itself, e.g.,
        :class:`~qiskit_addon_opt_mapper.converters.MaximizeToMinimize` on a minimization problem,
        so its result has the same metadata object. A problem rebuilt by :meth:`from_dict` or
        :meth:`from_json` holds its own copy.

        Returns:
            The metadata dictionary.
        """
        return self._metadata

    @metadata.setter
    def metadata(self, metadata: dict[str, object]) -> None:
        """Sets the metadata of the problem.

        Args:
            metadata: The metadata dictionary.

        Raises:
            OptimizationError: if ``metadata`` is not a dictionary.
        """
        if not isinstance(metadata, dict):
            raise OptimizationError(f"metadata must be a dict, got {type(metadata).__name__}")
        self._metadata = metadata

    @property
    def status(self) -> OptimizationProblemStatus:
        """Status of the optimization problem.

        It can be infeasible due to variable substitution.

        Returns:
            The status of the optimization problem
        """
        return self._status

    @property
    def variables(self) -> list[Variable]:
        """Returns the list of variables of the optimization problem.

        Returns:
            list of variables.
        """
        return self._variables

    @property
    def variables_index(self) -> dict[str, int]:
        """Returns the dictionary that maps the name of a variable to its index.

        Returns:
            The variable index dictionary.
        """
        return self._variables_index

    def _add_variable(
        self,
        lowerbound: float | int,
        upperbound: float | int,
        vartype: VarType,
        name: str | None,
        internal: bool = False,
    ) -> Variable:
        if not name:
            name = "x"
            key_format = "{}"
        else:
            key_format = ""
        return self._add_variables(1, lowerbound, upperbound, vartype, name, key_format, internal)[
            1
        ][0]

    def _add_variables(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int,
        upperbound: float | int,
        vartype: VarType,
        name: str | None,
        key_format: str,
        internal: bool = False,
    ) -> tuple[list[str], list[Variable]]:
        """Add variables."""
        if isinstance(keys, int) and keys < 1:
            raise OptimizationError(f"Cannot create non-positive number of variables: {keys}")
        if not name:
            name = "x"
        if "@" in name and not internal:
            warnings.warn(
                f"Variable name '{name}' contains '@', which is reserved for internal variables.",
                stacklevel=2,
            )

        if "{{}}" in key_format:
            raise OptimizationError(f"Formatter cannot contain nested substitutions: {key_format}")
        if key_format.count("{}") > 1:
            raise OptimizationError(
                f"Formatter cannot contain more than one substitution: {key_format}"
            )

        def _find_name(name, key_format, k):
            prev = None
            while True:
                new_name = name + key_format.format(k)
                if new_name == prev:
                    raise OptimizationError(f"Variable name already exists: {new_name}")
                if new_name in self._variables_index:
                    k += 1
                    prev = new_name
                else:
                    break
            return new_name, k + 1

        names = []
        variables = []
        k = self.get_num_vars()
        lst = keys if isinstance(keys, Sequence) else range(keys)
        for key in lst:
            if isinstance(keys, Sequence):
                indexed_name = name + key_format.format(key)
            else:
                indexed_name, k = _find_name(name, key_format, k)
            if indexed_name in self._variables_index:
                raise OptimizationError(f"Variable name already exists: {indexed_name}")
            self._check_name(indexed_name, "Variable")
            names.append(indexed_name)
            self._variables_index[indexed_name] = self.get_num_vars()
            variable = Variable(self, indexed_name, lowerbound, upperbound, vartype)
            self._variables.append(variable)
            variables.append(variable)
        return names, variables

    def _var_dict(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int,
        upperbound: float | int,
        vartype: VarType,
        name: str | None,
        key_format: str,
    ) -> dict[str, Variable]:
        """Adds a positive number of variables to the variable list and index.

        Returns a dictionary mapping the variable names to their instances.
        If 'key_format' is present,
        the next 'var_count' available indices are substituted into 'key_format' and appended
        to 'name'.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            vartype: The type of the variable(s).
            name: The name(s) of the variable(s).
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return dict(
            zip(
                *self._add_variables(keys, lowerbound, upperbound, vartype, name, key_format),
                strict=False,
            )
        )

    def _var_list(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int,
        upperbound: float | int,
        vartype: VarType,
        name: str | None,
        key_format: str,
    ) -> list[Variable]:
        """Adds a positive number of variables to the variable list and index.

        Returns a list of variable instances.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            vartype: The type of the variable(s).
            name: The name(s) of the variable(s).
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._add_variables(keys, lowerbound, upperbound, vartype, name, key_format)[1]

    def continuous_var(
        self,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
    ) -> Variable:
        """Adds a continuous variable to the optimization problem.

        Args:
            lowerbound: The lowerbound of the variable.
            upperbound: The upperbound of the variable.
            name: The name of the variable.
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.


        Returns:
            The added variable.

        Raises:
            OptimizationError: if the variable name is already occupied.
        """
        return self._add_variable(lowerbound, upperbound, Variable.Type.CONTINUOUS, name)

    def continuous_var_dict(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
        key_format: str = "{}",
    ) -> dict[str, Variable]:
        """Uses 'var_dict' to construct a dictionary of continuous variables.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_dict(
            keys=keys,
            lowerbound=lowerbound,
            upperbound=upperbound,
            vartype=Variable.Type.CONTINUOUS,
            name=name,
            key_format=key_format,
        )

    def continuous_var_list(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
        key_format: str = "{}",
    ) -> list[Variable]:
        """Uses 'var_list' to construct a list of continuous variables.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A list of variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_list(
            keys, lowerbound, upperbound, Variable.Type.CONTINUOUS, name, key_format
        )

    def binary_var(self, name: str | None = None) -> Variable:
        """Adds a binary variable to the optimization problem.

        Args:
            name: The name of the variable.
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.


        Returns:
            The added variable.

        Raises:
            OptimizationError: if the variable name is already occupied.
        """
        return self._add_variable(0, 1, Variable.Type.BINARY, name)

    def binary_var_dict(
        self,
        keys: int | Sequence,
        name: str | None = None,
        key_format: str = "{}",
    ) -> dict[str, Variable]:
        """Uses 'var_dict' to construct a dictionary of binary variables.

        Args:
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_dict(
            keys=keys,
            lowerbound=0,
            upperbound=1,
            vartype=Variable.Type.BINARY,
            name=name,
            key_format=key_format,
        )

    def binary_var_list(
        self,
        keys: int | Sequence,
        name: str | None = None,
        key_format: str = "{}",
    ) -> list[Variable]:
        """Uses 'var_list' to construct a list of binary variables.

        Args:
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A list of variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_list(keys, 0, 1, Variable.Type.BINARY, name, key_format)

    def integer_var(
        self,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
    ) -> Variable:
        """Adds an integer variable to the optimization problem.

        Args:
            lowerbound: The lowerbound of the variable.
            upperbound: The upperbound of the variable.
            name: The name of the variable.
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.


        Returns:
            The added variable.

        Raises:
            OptimizationError: if the variable name is already occupied.
        """
        return self._add_variable(lowerbound, upperbound, Variable.Type.INTEGER, name)

    def integer_var_dict(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
        key_format: str = "{}",
    ) -> dict[str, Variable]:
        """Uses 'var_dict' to construct a dictionary of integer variables.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_dict(
            keys=keys,
            lowerbound=lowerbound,
            upperbound=upperbound,
            vartype=Variable.Type.INTEGER,
            name=name,
            key_format=key_format,
        )

    def integer_var_list(  # pylint: disable=too-many-positional-arguments
        self,
        keys: int | Sequence,
        lowerbound: float | int = 0,
        upperbound: float | int = INFINITY,
        name: str | None = None,
        key_format: str = "{}",
    ) -> list[Variable]:
        """Uses 'var_list' to construct a list of integer variables.

        Args:
            lowerbound: The lower bound of the variable(s).
            upperbound: The upper bound of the variable(s).
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).
            keys: If keys: int, it is interpreted as the number of variables to construct.
                  Otherwise, the elements of the sequence are converted to strings via 'str' and
                  substituted into `key_format`.


        Returns:
            A list of variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_list(keys, lowerbound, upperbound, Variable.Type.INTEGER, name, key_format)

    def spin_var(self, name: str | None = None) -> Variable:
        """Adds a spin variable to the optimization program.

        Args:
            name: The name of the variable.
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.


        Returns:
            The added variable.

        Raises:
            OptimizationError: if the variable name is already occupied.
        """
        return self._add_variable(-1, 1, Variable.Type.SPIN, name)

    def spin_var_dict(
        self,
        keys: int | Sequence,
        name: str | None = None,
        key_format: str = "{}",
    ) -> dict[str, Variable]:
        """Uses 'var_dict' to construct a dictionary of spin variables.

        Args:
            keys: If keys: int, it is interpreted as the number of variables to construct.
                Otherwise, the elements of the sequence are converted to strings via 'str' and
                substituted into `key_format`.
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).



        Returns:
            A dictionary mapping the variable names to variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_dict(
            keys=keys,
            lowerbound=-1,
            upperbound=1,
            vartype=Variable.Type.SPIN,
            name=name,
            key_format=key_format,
        )

    def spin_var_list(
        self,
        keys: int | Sequence,
        name: str | None = None,
        key_format: str = "{}",
    ) -> list[Variable]:
        """Uses 'var_list' to construct a list of spin variables.

        Args:
            keys: If keys: int, it is interpreted as the number of variables to construct.
                Otherwise, the elements of the sequence are converted to strings via 'str' and
                substituted into `key_format`.
            name: The name(s) of the variable(s).
                If it's ``None`` or empty ``""``, the default name, e.g., ``x0``, is used.
            key_format: The format used to name/index the variable(s).


        Returns:
            A list of variable instances.

        Raises:
            OptimizationError: if the variable name is already taken.
            OptimizationError: if less than one variable instantiation is attempted.
            OptimizationError: if `key_format` has more than one substitution or a
                                     nested substitution.
        """
        return self._var_list(keys, -1, 1, Variable.Type.SPIN, name, key_format)

    def get_variable(self, i: int | str) -> Variable:
        """Returns a variable for a given name or index.

        Args:
            i: the index or name of the variable.


        Returns:
            The corresponding variable.
        """
        if isinstance(i, int | np.integer):
            return self.variables[i]
        return self.variables[self._variables_index[i]]

    def get_num_vars(self, vartype: VarType | None = None) -> int:
        """Returns the total number of variables or the number of variables of the specified type.

        Args:
            vartype: The type to be filtered on. All variables are counted if None.


        Returns:
            The total number of variables.
        """
        if vartype:
            return sum(variable.vartype == vartype for variable in self._variables)
        return len(self._variables)

    def get_num_continuous_vars(self) -> int:
        """Returns the total number of continuous variables.

        Returns:
            The total number of continuous variables.
        """
        return self.get_num_vars(Variable.Type.CONTINUOUS)

    def get_num_binary_vars(self) -> int:
        """Returns the total number of binary variables.

        Returns:
            The total number of binary variables.
        """
        return self.get_num_vars(Variable.Type.BINARY)

    def get_num_integer_vars(self) -> int:
        """Returns the total number of integer variables.

        Returns:
            The total number of integer variables.
        """
        return self.get_num_vars(Variable.Type.INTEGER)

    def get_num_spin_vars(self) -> int:
        """Returns the total number of spin variables.

        Returns:
            The total number of spin variables.
        """
        return self.get_num_vars(Variable.Type.SPIN)

    @property
    def linear_constraints(self) -> list[LinearConstraint]:
        """Returns the list of linear constraints of the optimization problem.

        Returns:
            List of linear constraints.
        """
        return self._linear_constraints

    @property
    def linear_constraints_index(self) -> dict[str, int]:
        """Returns the dictionary that maps the name of a linear constraint to its index.

        Returns:
            The linear constraint index dictionary.
        """
        return self._linear_constraints_index

    def linear_constraint(  # pylint: disable=too-many-positional-arguments
        self,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float] = None,
        sense: str | ConstraintSense = "<=",
        rhs: float = 0.0,
        name: str | None = None,
        representation: Representation = Representation.DENSE,
    ) -> LinearConstraint:
        """Adds a linear equality constraint to the optimization problem.

        The constraint is of the form:
            ``(linear * x) sense rhs``.

        Args:
            linear: The linear coefficients of the left-hand side of the constraint.
            sense: The sense of the constraint,

              - ``==``, ``=``, ``E``, and ``EQ`` denote 'equal to'.
              - ``>=``, ``>``, ``G``, and ``GE`` denote 'greater-than-or-equal-to'.
              - ``<=``, ``<``, ``L``, and ``LE`` denote 'less-than-or-equal-to'.

            rhs: The right-hand side of the constraint.
            name: The name of the constraint.
                If it's ``None`` or empty ``""``, the default name, e.g., ``c0``, is used.
            representation: The internal storage representation of ``linear``.


        Returns:
            The added constraint.

        Raises:
            OptimizationError: if the constraint name already exists or the sense is not
                valid.
        """
        if name:
            if name in self.linear_constraints_index:
                raise OptimizationError(f"Linear constraint's name already exists: {name}")
            self._check_name(name, "Linear constraint")
        else:
            k = self.get_num_linear_constraints()
            while f"c{k}" in self.linear_constraints_index:
                k += 1
            name = f"c{k}"
        self.linear_constraints_index[name] = len(self.linear_constraints)
        if linear is None:
            linear = {}
        constraint = LinearConstraint(
            self, name, linear, Constraint.Sense.convert(sense), rhs, representation=representation
        )
        self.linear_constraints.append(constraint)
        return constraint

    def get_linear_constraint(self, i: int | str) -> LinearConstraint:
        """Returns a linear constraint for a given name or index.

        Args:
            i: the index or name of the constraint.


        Returns:
            The corresponding constraint.

        Raises:
            IndexError: if the index is out of the list size
            KeyError: if the name does not exist
        """
        if isinstance(i, int):
            return self._linear_constraints[i]
        return self._linear_constraints[self._linear_constraints_index[i]]

    def get_num_linear_constraints(self) -> int:
        """Returns the number of linear constraints.

        Returns:
            The number of linear constraints.
        """
        return len(self._linear_constraints)

    @property
    def quadratic_constraints(self) -> list[QuadraticConstraint]:
        """Returns the list of quadratic constraints of the optimization problem.

        Returns:
            List of quadratic constraints.
        """
        return self._quadratic_constraints

    @property
    def quadratic_constraints_index(self) -> dict[str, int]:
        """Returns the dictionary that maps the name of a quadratic constraint to its index.

        Returns:
            The quadratic constraint index dictionary.
        """
        return self._quadratic_constraints_index

    def quadratic_constraint(  # pylint: disable=too-many-positional-arguments
        self,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float] = None,
        quadratic: (
            ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
        ) = None,
        sense: str | ConstraintSense = "<=",
        rhs: float = 0.0,
        name: str | None = None,
        linear_representation: Representation = Representation.DENSE,
        quadratic_representation: Representation | None = None,
    ) -> QuadraticConstraint:
        """Adds a quadratic equality constraint to the optimization problem.

        The constraint is of the form:
            ``(x * quadratic * x + linear * x) sense rhs``.

        Args:
            linear: The linear coefficients of the constraint.
            quadratic: The quadratic coefficients of the constraint.
            sense: The sense of the constraint,

              - ``==``, ``=``, ``E``, and ``EQ`` denote 'equal to'.
              - ``>=``, ``>``, ``G``, and ``GE`` denote 'greater-than-or-equal-to'.
              - ``<=``, ``<``, ``L``, and ``LE`` denote 'less-than-or-equal-to'.

            rhs: The right-hand side of the constraint.
            name: The name of the constraint.
                If it's ``None`` or empty ``""``, the default name, e.g., ``q0``, is used.
            linear_representation: The internal storage representation of ``linear``.
            quadratic_representation: The internal storage representation of ``quadratic``. If
                not given, the default of :class:`QuadraticExpression` applies.


        Returns:
            The added constraint.

        Raises:
            OptimizationError: if the constraint name already exists.
        """
        if name:
            if name in self.quadratic_constraints_index:
                raise OptimizationError(f"Quadratic constraint name already exists: {name}")
            self._check_name(name, "Quadratic constraint")
        else:
            k = self.get_num_quadratic_constraints()
            while f"q{k}" in self.quadratic_constraints_index:
                k += 1
            name = f"q{k}"
        self.quadratic_constraints_index[name] = len(self.quadratic_constraints)
        if linear is None:
            linear = {}
        if quadratic is None:
            quadratic = {}
        constraint = QuadraticConstraint(
            self,
            name,
            linear,
            quadratic,
            Constraint.Sense.convert(sense),
            rhs,
            linear_representation=linear_representation,
            quadratic_representation=quadratic_representation,
        )
        self.quadratic_constraints.append(constraint)
        return constraint

    def get_quadratic_constraint(self, i: int | str) -> QuadraticConstraint:
        """Returns a quadratic constraint for a given name or index.

        Args:
            i: the index or name of the constraint.


        Returns:
            The corresponding constraint.

        Raises:
            IndexError: if the index is out of the list size
            KeyError: if the name does not exist
        """
        if isinstance(i, int):
            return self._quadratic_constraints[i]
        return self._quadratic_constraints[self._quadratic_constraints_index[i]]

    def get_num_quadratic_constraints(self) -> int:
        """Returns the number of quadratic constraints.

        Returns:
            The number of quadratic constraints.
        """
        return len(self._quadratic_constraints)

    @property
    def higher_order_constraints(self) -> list[HigherOrderConstraint]:
        """Returns the list of higher-order constraints."""
        return self._higher_order_constraints

    @property
    def higher_order_constraints_index(self) -> dict[str, int]:
        """Returns the name -> index map for higher-order constraints."""
        return self._higher_order_constraints_index

    def higher_order_constraint(  # pylint: disable=too-many-positional-arguments
        self,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float] = None,
        quadratic: (
            ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
        ) = None,
        higher_order: dict[int, CoeffLike] | None = None,
        sense: str | ConstraintSense = "<=",
        rhs: float = 0.0,
        name: str | None = None,
        linear_representation: Representation = Representation.DENSE,
        quadratic_representation: Representation | None = None,
    ) -> HigherOrderConstraint:
        r"""Adds a higher-order constraint.

        e.g. linear(x) + x^T Q x + sum_{k>=3}  sum_{\|t\|=k} C_k[t] * prod_{i in t} x[i] `sense` `rhs`
        where `sense` is one of the ConstraintSense values (e.g., LE, <=) and `rhs` is a float.
        Supports both a single higher-order term (order+coeffs) and multiple via
        higher_orders={k: coeffs}.

        Args:
            linear: The coefficients for the linear part of the constraint.
            quadratic: The coefficients for the quadratic part of the constraint.
            higher_order: A single higher-order expression or a dictionary of {order: coeffs}
                for multiple orders (k>=3).
            sense: The sense of the constraint (e.g., LE, <=).
            rhs: The right-hand-side value of the constraint.
            name: The name of the constraint.
                If it's ``None`` or empty ``""``, the default name, e.g., ``h0``, is used.
            linear_representation: The internal storage representation of ``linear``.
            quadratic_representation: The internal storage representation of ``quadratic``. If
                not given, the default of :class:`QuadraticExpression` applies.
        """
        # Handle constraint name
        if name:
            if name in self.higher_order_constraints_index:
                raise OptimizationError(f"Higher-order constraint name already exists: {name}")
            self._check_name(name, "Higher-order constraint")
        else:
            k = self.get_num_higher_order_constraints()
            while f"h{k}" in self.higher_order_constraints_index:
                k += 1
            name = f"h{k}"

        # Default empty expressions if None
        if linear is None:
            linear = {}
        if quadratic is None:
            quadratic = {}

        # Build the constraint
        con = HigherOrderConstraint(
            self,
            name=name,
            linear=linear,
            quadratic=quadratic,
            higher_order=higher_order,
            sense=Constraint.Sense.convert(sense),
            rhs=rhs,
            linear_representation=linear_representation,
            quadratic_representation=quadratic_representation,
        )

        # Register the constraint
        self.higher_order_constraints_index[name] = len(self.higher_order_constraints)
        self.higher_order_constraints.append(con)
        return con

    def get_higher_order_constraint(self, i: int | str) -> HigherOrderConstraint:
        """Returns a higher-order constraint for a given name or index.

        Args:
            i: the index or name of the constraint.


        Returns:
            The corresponding constraint.
        """
        if isinstance(i, int):
            return self._higher_order_constraints[i]
        return self._higher_order_constraints[self._higher_order_constraints_index[i]]

    def get_num_higher_order_constraints(self) -> int:
        """Returns the number of higher-order constraints.

        Returns:
        The number of higher-order constraints.
        """
        return len(self._higher_order_constraints)

    # (optional) iterator helper used by pretty-printer fallback
    def iter_higher_order_constraints(self):
        """Yields all higher-order constraints (for pretty printing)."""
        return iter(self._higher_order_constraints)

    def remove_linear_constraint(self, i: str | int) -> None:
        """Remove a linear constraint.

        Args:
            i: an index or a name of a linear constraint

        Raises:
            KeyError: if name does not exist
            IndexError: if index is out of range
        """
        if isinstance(i, str):
            i = self._linear_constraints_index[i]
        del self._linear_constraints[i]
        self._linear_constraints_index = {
            cst.name: j for j, cst in enumerate(self._linear_constraints)
        }

    def remove_quadratic_constraint(self, i: str | int) -> None:
        """Remove a quadratic constraint.

        Args:
            i: an index or a name of a quadratic constraint

        Raises:
            KeyError: if name does not exist
            IndexError: if index is out of range
        """
        if isinstance(i, str):
            i = self._quadratic_constraints_index[i]
        del self._quadratic_constraints[i]
        self._quadratic_constraints_index = {
            cst.name: j for j, cst in enumerate(self._quadratic_constraints)
        }

    def remove_higher_order_constraint(self, i: str | int) -> None:
        """Remove a higher-order constraint.

        Args:
            i: an index or a name of a higher-order constraint
        Raises:
            KeyError: if name does not exist
            IndexError: if index is out of range.
        """
        if isinstance(i, str):
            i = self._higher_order_constraints_index[i]
        del self._higher_order_constraints[i]
        self._higher_order_constraints_index = {
            cst.name: j for j, cst in enumerate(self._higher_order_constraints)
        }

    def substitute_variables(
        self: _T,
        constants: dict[str | int, float] | None = None,
        variables: dict[str | int, tuple[str | int, float]] | None = None,
    ) -> _T:
        """Substitutes variables with constants or other variables.

        Args:
            constants: replace variable by constant
                e.g., ``{'x': 2}`` means ``x`` is substituted with 2

            variables: replace variables by weighted other variable
                need to copy everything using name reference to make sure that indices are matched
                correctly. The lower and upper bounds are updated accordingly.
                e.g., ``{'x': ('y', 2)}`` means ``x`` is substituted with ``y * 2``


        Returns:
            An optimization problem of the same class by substituting variables with constants or
            other variables. If the substitution is valid, ``status`` is still
            ``Status.VALID``. Otherwise, it gets ``Status.INFEASIBLE``.

            Objectives are never dropped: an objective whose coefficients all vanish is kept as a
            pure constant.

        Raises:
            OptimizationError: if the substitution is invalid as follows.

                - Same variable is substituted multiple times.
                - Coefficient of variable substitution is zero.
        """
        # pylint: disable=cyclic-import
        from .substitute_variables import substitute_variables

        return substitute_variables(self, constants, variables)

    def prettyprint(self, wrap: int = 80) -> str:
        """Returns a pretty printed string of this problem.

        Args:
            wrap: The text width to wrap the output strings. It is disabled by setting 0.
                Note that some strings might exceed this value, for example, a long variable
                name won't be wrapped. The default value is 80.


        Returns:
            A pretty printed string representing the problem.

        Raises:
            OptimizationError: if there is a non-printable name.
        """
        # pylint: disable=cyclic-import
        from qiskit_addon_opt_mapper.translators.prettyprint import prettyprint

        return prettyprint(self, wrap)

    def _copy_from(self, other: "BaseOptimizationProblem", include_name: bool) -> None:
        """Copy another OptimizationProblem to this updating OptimizationProblemElement.

        Note: this breaks the consistency of `other`. You cannot use `other` after the copy.

        Args:
            other: The optimization problem to be copied from.
            include_name: Whether this method copies the problem name or not.
        """
        for attr, val in vars(other).items():
            if attr == "_name" and not include_name:
                continue
            if isinstance(val, OptimizationProblemElement):
                val.optimization_problem = self
            if isinstance(val, list):
                for elem in val:
                    if isinstance(elem, OptimizationProblemElement):
                        elem.optimization_problem = self
            setattr(self, attr, val)

    def get_feasibility_info(
        self, x: list[float] | np.ndarray
    ) -> tuple[bool, list[Variable], list[Constraint]]:
        """Returns whether a solution is feasible or not along with the violations.

        Args:
            x: a solution value, such as returned in an optimizer result.

        Returns:
            feasible: Whether the solution provided is feasible or not.
            list[Variable]: List of variables which are violated.
            list[Constraint]: List of constraints which are violated.

        Raises:
            OptimizationError: If the input `x` is not same len as total vars
        """
        # if input `x` is not the same len as the total vars, raise an error
        if len(x) != self.get_num_vars():
            raise OptimizationError(
                f"The size of solution `x`: {len(x)}, does not match the number of "
                f"problem variables: {self.get_num_vars()}"
            )

        # check whether the input satisfy the bounds of the problem
        violated_variables = []
        for i, val in enumerate(x):
            variable = self.get_variable(i)
            if (
                val < variable.lowerbound and not _isclose_with_abs_tol(val, variable.lowerbound)
            ) or (
                val > variable.upperbound and not _isclose_with_abs_tol(val, variable.upperbound)
            ):
                violated_variables.append(variable)

        # check whether the input satisfy the constraints of the problem
        violated_constraints = []
        all_constraints = (
            cast(list[Constraint], self._linear_constraints)
            + cast(list[Constraint], self._quadratic_constraints)
            + cast(list[Constraint], self._higher_order_constraints)
        )
        for constraint in all_constraints:
            lhs = constraint.evaluate(x)
            if (
                (
                    constraint.sense == ConstraintSense.LE
                    and lhs > constraint.rhs
                    and not _isclose_with_abs_tol(lhs, constraint.rhs)
                )
                or (
                    constraint.sense == ConstraintSense.GE
                    and lhs < constraint.rhs
                    and not _isclose_with_abs_tol(lhs, constraint.rhs)
                )
                or (
                    constraint.sense == ConstraintSense.EQ
                    and not _isclose_with_abs_tol(lhs, constraint.rhs)
                )
            ):
                violated_constraints.append(constraint)

        feasible = not violated_variables and not violated_constraints

        return feasible, violated_variables, violated_constraints

    def is_feasible(self, x: list[float] | np.ndarray) -> bool:
        """Returns whether a solution is feasible or not.

        Args:
            x: a solution value, such as returned in an optimizer result.


        Returns:
            ``True`` if the solution provided is feasible otherwise ``False``.

        """
        feasible, _, _ = self.get_feasibility_info(x)

        return feasible

    @staticmethod
    def _check_name(name: str, name_type: str) -> None:
        """Displays a warning message if a name string is not printable."""
        if not name.isprintable():
            warn(f"{name_type} name is not printable: {name!r}", stacklevel=2)
