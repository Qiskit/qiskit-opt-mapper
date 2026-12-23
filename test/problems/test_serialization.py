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


"""Tests for problem serialization and problem equality."""

import copy
import gc
import io
import json
import math
import threading

import numpy as np
import pytest
import qiskit_addon_opt_mapper
from qiskit_addon_opt_mapper import (
    INFINITY,
    BaseOptimizationProblem,
    MultiObjectiveProblem,
    OptimizationError,
    OptimizationProblem,
    converters,
)
from qiskit_addon_opt_mapper.problems import ObjSense, Representation
from qiskit_addon_opt_mapper.problems.serialization import (
    SCHEMA_VERSION,
    nonzero_terms,
    problem_from_dict,
)


def _constrained() -> OptimizationProblem:
    problem = OptimizationProblem("constrained")
    problem.binary_var("a")
    problem.integer_var(-2, 5, "b")
    problem.continuous_var(-INFINITY, INFINITY, "c")
    problem.continuous_var(0.5, 2.5, "d")
    problem.minimize(
        constant=1.5,
        linear={"a": 1, "c": -2},
        quadratic={("a", "b"): 3, ("b", "a"): 1, ("d", "d"): -0.25},
        higher_order={3: {("a", "b", "c"): 2.0}, 4: {(0, 1, 2, 3): -1.0}},
        name="obj",
    )
    problem.linear_constraint({"a": 1, "b": 2}, "<=", 4, "lc")
    problem.linear_constraint({"c": 1}, ">=", -1.5)
    problem.quadratic_constraint({"a": 1}, {("a", "b"): 1}, "==", 2, "qc")
    problem.higher_order_constraint({"a": 1}, {("a", "b"): 1}, {3: {(0, 1, 2): 1.0}}, ">=", 1)
    problem.metadata = {"source": "test", "nested": {"xs": [1, 2.5, None, True]}}
    return problem


def _spin() -> OptimizationProblem:
    problem = OptimizationProblem("spin")
    problem.spin_var_list(3)
    problem.maximize(linear=[1, 0, -1], quadratic={(0, 2): 2})
    return problem


def _multi() -> MultiObjectiveProblem:
    problem = MultiObjectiveProblem("multi")
    problem.binary_var_list(4, name="y")
    problem.add_objective(constant=2, linear=[1, 2, 3, 4])
    problem.add_objective(quadratic={(0, 1): 1.5}, sense="max", name="g")
    problem.add_objective(higher_order={3: {(0, 1, 2): 1.0}}, name="h")
    problem.linear_constraint([1, 1, 1, 1], "==", 2)
    problem.quadratic_constraint(quadratic={(0, 1): 1}, sense="<=", rhs=1)
    problem.metadata = {"pareto": True}
    return problem


def _with_representation(rep: Representation, quadratic_zero: bool = False) -> OptimizationProblem:
    """The same problem, stored with ``rep``; optionally with an explicit zero coefficient."""
    problem = OptimizationProblem("p")
    problem.binary_var_list(3)
    problem.minimize(
        linear=[1, 0, 2],
        quadratic={(0, 1): 1, (1, 2): 0} if quadratic_zero else {(0, 1): 1},
        linear_representation=rep,
        quadratic_representation=rep,
    )
    return problem


@pytest.fixture(
    params=[
        pytest.param(OptimizationProblem, id="empty-single"),
        pytest.param(MultiObjectiveProblem, id="empty-multi"),
        pytest.param(_constrained, id="constrained"),
        pytest.param(_spin, id="spin"),
        pytest.param(_multi, id="multi"),
    ]
)
def problem(request):
    """Problems covering every kind of element."""
    return request.param()


# ----------------------------------------------------------------------------------- round trips


def _via_dict(problem, tmp_path):  # pylint: disable=unused-argument
    return type(problem).from_dict(problem.to_dict())


def _via_json_string(problem, tmp_path):  # pylint: disable=unused-argument
    return type(problem).from_json(problem.to_json())


def _via_path(problem, tmp_path):
    path = tmp_path / "problem.json"
    assert problem.to_json(path) is None
    return type(problem).from_json(path)


def _via_str_path(problem, tmp_path):
    path = tmp_path / "problem.json"
    problem.to_json(str(path))
    return type(problem).from_json(str(path))


def _via_buffer(problem, tmp_path):  # pylint: disable=unused-argument
    buffer = io.StringIO()
    problem.to_json(buffer)
    buffer.seek(0)
    return type(problem).from_json(buffer)


@pytest.mark.parametrize(
    "round_trip",
    [
        pytest.param(_via_dict, id="dict"),
        pytest.param(_via_json_string, id="json_str"),
        pytest.param(_via_path, id="path"),
        pytest.param(_via_str_path, id="str_path"),
        pytest.param(_via_buffer, id="buffer"),
    ],
)
def test_round_trip(problem, round_trip, tmp_path):
    """Every transport restores an equal problem of the same class, with its metadata."""
    restored = round_trip(problem, tmp_path)
    assert restored == problem
    assert type(restored) is type(problem)
    assert restored.metadata == problem.metadata
    assert restored.to_dict() == problem.to_dict()


def test_dict_is_json_compatible(problem):
    """The dictionary survives a trip through the ``json`` module unchanged."""
    data = problem.to_dict()
    assert json.loads(json.dumps(data)) == data


def test_base_class_picks_the_class_from_the_data(problem):
    """``BaseOptimizationProblem.from_dict`` builds the class named in the data."""
    restored = BaseOptimizationProblem.from_dict(problem.to_dict())
    assert restored == problem
    assert type(restored) is type(problem)


def test_schema_identifiers_are_stable():
    """The ``format`` and ``version`` of written payloads are part of the data contract."""
    data = OptimizationProblem().to_dict()
    assert (data["format"], data["version"]) == ("qiskit_opt_mapper.problem", 1)


def test_round_trip_restores_all_fields():
    """Spot-check restored values rather than relying on ``==`` alone."""
    restored = OptimizationProblem.from_dict(_constrained().to_dict())
    assert restored.name == "constrained"
    assert restored.objective.name == "obj"
    assert restored.objective.sense == ObjSense.MINIMIZE
    assert restored.objective.constant == 1.5
    assert restored.objective.quadratic.to_dict() == {(0, 1): 4.0, (3, 3): -0.25}
    assert restored.objective.higher_order[3].to_dict() == {(0, 1, 2): 2.0}
    assert restored.objective.higher_order[4].to_dict() == {(0, 1, 2, 3): -1.0}
    assert [v.name for v in restored.variables] == ["a", "b", "c", "d"]
    assert restored.get_variable("c").lowerbound == -INFINITY
    assert restored.get_variable("b").lowerbound == -2
    assert [c.name for c in restored.linear_constraints] == ["lc", "c1"]
    assert restored.get_quadratic_constraint("qc").rhs == 2
    assert restored.get_higher_order_constraint(0).higher_order[3].to_dict() == {(0, 1, 2): 1.0}
    assert restored.metadata == {"source": "test", "nested": {"xs": [1, 2.5, None, True]}}


def test_multi_objective_names_and_senses_survive():
    """Objective order, names (also defaulted ones) and senses are preserved."""
    restored = MultiObjectiveProblem.from_dict(_multi().to_dict())
    assert [o.name for o in restored.objectives] == ["f0", "g", "h"]
    assert [o.sense for o in restored.objectives] == [
        ObjSense.MINIMIZE,
        ObjSense.MAXIMIZE,
        ObjSense.MINIMIZE,
    ]
    assert restored.objectives_index == {"f0": 0, "g": 1, "h": 2}


@pytest.mark.parametrize("representation", list(Representation))
def test_representation_is_preserved(representation):
    """Storage representations are restored, although equality ignores them."""
    problem = OptimizationProblem()
    problem.binary_var_list(3)
    quadratic_rep = representation
    linear_rep = Representation.DOK if representation == Representation.CSC else representation
    problem.minimize(
        linear={0: 1, 2: 3},
        quadratic={(0, 1): 2},
        linear_representation=linear_rep,
        quadratic_representation=quadratic_rep,
    )
    problem.linear_constraint({1: 1}, "<=", 1, representation=linear_rep)
    restored = OptimizationProblem.from_dict(problem.to_dict())
    assert restored.objective.linear.representation == linear_rep
    assert restored.objective.quadratic.representation == quadratic_rep
    assert restored.linear_constraints[0].linear.representation == linear_rep
    assert restored == problem


def test_unspecified_quadratic_representation_stays_unspecified():
    """A defaulted quadratic representation is re-evaluated, not frozen."""
    problem = OptimizationProblem()
    problem.binary_var_list(2)
    problem.minimize(linear=[1, 1])
    assert problem.to_dict()["objectives"][0]["quadratic"]["representation"] is None
    restored = OptimizationProblem.from_dict(problem.to_dict())
    assert restored.objective.quadratic.representation == problem.objective.quadratic.representation


def test_infeasible_status_round_trips():
    """An infeasible status is restored."""
    problem = OptimizationProblem()
    problem.binary_var("x")
    problem.linear_constraint({"x": 1}, "==", 1)
    infeasible = problem.substitute_variables(constants={"x": 0})
    assert infeasible.status == OptimizationProblem.Status.INFEASIBLE
    restored = OptimizationProblem.from_dict(infeasible.to_dict())
    assert restored.status == OptimizationProblem.Status.INFEASIBLE
    assert restored == infeasible


# ------------------------------------------------------------------------------ equality and hash


def test_eq_and_hash_ignore_representation_and_zero_coefficients():
    """Everything that ``==`` ignores must not change the hash."""
    problems = [
        _with_representation(rep, quadratic_zero=True)
        for rep in (Representation.DENSE, Representation.CSR, Representation.DOK)
    ]
    problems.append(_with_representation(Representation.DENSE))
    assert all(p == problems[0] for p in problems)
    assert len({p.hash_problem_data() for p in problems}) == 1


def test_int_and_float_coefficients_are_equal_with_equal_hashes():
    """``1`` and ``1.0`` are the same number, so ``==`` and ``hash`` must agree."""
    ints, floats = OptimizationProblem(), OptimizationProblem()
    for p, value in ((ints, 1), (floats, 1.0)):
        p.integer_var(0, 5, "x")
        p.minimize(constant=value, linear={"x": value})
        p.linear_constraint({"x": value}, "<=", value)
    assert ints == floats
    assert ints.hash_problem_data() == floats.hash_problem_data()


def test_equal_problems_have_equal_hashes(problem):
    """The content hash is consistent with ``==``, so it can key a dictionary."""
    restored = type(problem).from_dict(problem.to_dict())
    assert restored == problem
    assert restored.hash_problem_data() == problem.hash_problem_data()
    assert {problem.hash_problem_data(): "value"}[restored.hash_problem_data()] == "value"


def test_problems_are_not_hashable():
    """Problems are mutable and compare by value, so ``hash`` and sets refuse them."""
    problem = _constrained()
    with pytest.raises(TypeError, match="unhashable"):
        hash(problem)
    with pytest.raises(TypeError, match="unhashable"):
        _ = {problem}


def test_content_hash_follows_modifications():
    """The content hash changes with the problem and comes back with the content."""
    problem = _constrained()
    before = problem.hash_problem_data()
    constant = problem.objective.constant
    problem.objective.constant = constant + 1
    assert problem.hash_problem_data() != before
    problem.objective.constant = constant
    assert problem.hash_problem_data() == before


_MUTATIONS = {
    "name": lambda p: setattr(p, "name", "other"),
    "variable_bound": lambda p: setattr(p.get_variable("b"), "upperbound", 6),
    "extra_variable": lambda p: p.integer_var(0, 1, "extra"),
    "objective_constant": lambda p: setattr(p.objective, "constant", 9.0),
    "objective_name": lambda p: setattr(p.objective, "_name", "z"),
    "linear_constraint_coefficient": lambda p: p.linear_constraints[0].linear.__setitem__("a", 7),
    "linear_constraint_rhs": lambda p: setattr(p.linear_constraints[0], "rhs", 5),
    "quadratic_constraint_sense": lambda p: setattr(p.quadratic_constraints[0], "sense", "<="),
    "removed_higher_order_constraint": lambda p: p.remove_higher_order_constraint(0),
    "added_linear_constraint": lambda p: p.linear_constraint({"a": 1}, "==", 0, "new"),
    "status": lambda p: setattr(p, "_status", OptimizationProblem.Status.INFEASIBLE),
}


@pytest.mark.parametrize("mutate", list(_MUTATIONS.values()), ids=list(_MUTATIONS))
def test_content_change_breaks_eq_and_hash(mutate):
    """Every kind of element takes part in ``==`` and in ``hash``."""
    reference, changed = _constrained(), _constrained()
    assert reference == changed
    mutate(changed)
    assert changed != reference
    assert changed.hash_problem_data() != reference.hash_problem_data()


def test_eq_across_classes_and_types():
    """Single- and multi-objective problems are never equal, and other types are not problems."""
    assert OptimizationProblem() != MultiObjectiveProblem()
    assert OptimizationProblem() != "problem"
    # ``==`` would fall back to the reflected operation, so call the method to see the sentinel.
    assert OptimizationProblem().__eq__(1) is NotImplemented


def test_eq_is_reflexive_with_nan():
    """A problem equals itself even if it holds NaN, as ``math.isclose`` would not say."""

    def build():
        problem = OptimizationProblem()
        problem.continuous_var(name="x")
        problem.minimize(constant=float("nan"))
        return problem

    first, second = build(), build()
    assert first == first  # pylint: disable=comparison-with-itself
    assert first in [first]
    # Distinct problems that hold NaN follow the NaN semantics of ``==`` and are not equal.
    assert first != second


def test_metadata_does_not_affect_equality_or_hash():
    """Free-form metadata takes part in neither ``==``, ``isclose`` nor ``hash``."""
    first, second = _constrained(), _constrained()
    second.metadata = {"other": [1, 2], "unhashable": {"a": {"b": []}}}
    assert first.metadata != second.metadata
    assert first == second
    assert first.isclose(second)
    assert first.hash_problem_data() == second.hash_problem_data()
    second.metadata = {}
    assert first == second


def test_metadata_that_json_changes_still_round_trips_equal():
    """Metadata is normalized by JSON (tuples become lists), which does not affect ``==``."""
    problem = OptimizationProblem()
    problem.metadata = {"point": (1, 2)}
    restored = OptimizationProblem.from_dict(problem.to_dict())
    assert restored == problem
    assert restored.metadata == {"point": [1, 2]}


def test_restored_metadata_is_a_copy():
    """Problems rebuilt from the same dictionary do not share their metadata with it."""
    data = _constrained().to_dict()
    first, second = OptimizationProblem.from_dict(data), OptimizationProblem.from_dict(data)
    first.metadata["nested"]["xs"].append("changed")
    first.metadata["k"] = 1
    assert second.metadata == {"source": "test", "nested": {"xs": [1, 2.5, None, True]}}
    assert data["metadata"] == second.metadata


@pytest.mark.parametrize(
    "bounds", [(-float("inf"), float("inf")), (0, math.inf), (-np.inf, 3), (np.float64("-inf"), 0)]
)
def test_infinite_bounds_round_trip(bounds):
    """Infinite variable bounds are written as ``"inf"`` and ``"-inf"`` and read back."""
    problem = OptimizationProblem()
    problem.continuous_var(*bounds, name="x")
    problem.minimize(linear={"x": 1})
    data = problem.to_dict()
    expected = {math.inf: "inf", -math.inf: "-inf"}
    for key, bound in zip(("lowerbound", "upperbound"), bounds, strict=True):
        assert data["variables"][0][key] == expected.get(float(bound), bound)
    restored = OptimizationProblem.from_json(problem.to_json())
    assert restored == problem
    assert (restored.variables[0].lowerbound, restored.variables[0].upperbound) == bounds


def test_metadata_is_cleared_and_validated():
    """``clear`` resets metadata, and only dictionaries are accepted."""
    problem = OptimizationProblem()
    problem.metadata["k"] = 1
    problem.clear()
    assert not problem.metadata
    with pytest.raises(OptimizationError):
        problem.metadata = [1]  # type: ignore[assignment]


# ----------------------------------------------------------------------------------------- isclose


def _perturbed(delta):
    """Returns a problem and a copy with every kind of number shifted by ``delta``."""
    base = _constrained()
    data = copy.deepcopy(base.to_dict())
    data["variables"][3]["upperbound"] += delta
    obj = data["objectives"][0]
    obj["constant"] += delta
    obj["linear"]["terms"][0][1] += delta
    obj["quadratic"]["terms"][0][2] += delta
    obj["higher_order"]["3"][0][1] += delta
    data["linear_constraints"][0]["rhs"] += delta
    data["quadratic_constraints"][0]["quadratic"]["terms"][0][2] += delta
    data["higher_order_constraints"][0]["higher_order"]["3"][0][1] += delta
    return base, OptimizationProblem.from_dict(data)


@pytest.mark.parametrize(
    ("delta", "tolerances", "close"),
    [
        pytest.param(0.0, {}, True, id="identical"),
        pytest.param(1e-9, {}, True, id="1e-9_within_default_tolerance"),
        pytest.param(1e-5, {}, False, id="1e-5_beyond_default_tolerance"),
        pytest.param(1e-5, {"rel_tol": 1e-3, "abs_tol": 1e-3}, True, id="1e-5_within_loose"),
        pytest.param(1e-9, {"rel_tol": 0.0, "abs_tol": 0.0}, False, id="1e-9_exact"),
        pytest.param(1e-12, {"rel_tol": 0.0, "abs_tol": 0.0}, False, id="1e-12_exact"),
    ],
)
def test_isclose_accepts_shift_within_tolerance(delta, tolerances, close):
    """Every kind of number is compared with the tolerance, and ``==`` is always exact."""
    base, shifted = _perturbed(delta)
    assert base.isclose(shifted, **tolerances) is close
    assert shifted.isclose(base, **tolerances) is close
    assert (base == shifted) is (not delta)


def test_isclose_treats_missing_coefficients_as_zero():
    """A coefficient that is absent in one problem is zero there."""
    first = OptimizationProblem()
    first.binary_var_list(2)
    first.minimize(linear=[1, 1e-9])
    second = OptimizationProblem()
    second.binary_var_list(2)
    second.minimize(linear=[1, 0])
    assert first.isclose(second)
    assert first != second
    assert not first.isclose(second, abs_tol=1e-12, rel_tol=0.0)


def test_isclose_is_strict_for_non_numeric_differences():
    """Names, senses and classes must match exactly, whatever the tolerance."""
    reference = _constrained()
    other = _constrained()
    other.name = "other"
    assert not reference.isclose(other, rel_tol=1.0, abs_tol=1.0)
    other = _constrained()
    other.objective._sense = ObjSense.MAXIMIZE  # pylint: disable=protected-access
    assert not reference.isclose(other, rel_tol=1.0, abs_tol=1.0)
    assert not OptimizationProblem().isclose(MultiObjectiveProblem())
    assert not OptimizationProblem().isclose("problem")  # type: ignore[arg-type]
    assert reference.isclose(reference)


# ----------------------------------------------------------------------------------------- errors


def test_to_dict_rejects_bad_metadata():
    """Non-JSON metadata is reported when serializing."""
    problem = OptimizationProblem()
    problem.metadata = {"x": object()}
    with pytest.raises(OptimizationError, match="metadata"):
        problem.to_dict()
    problem.metadata = {"x": float("nan")}
    with pytest.raises(OptimizationError, match="metadata"):
        problem.to_json()


@pytest.mark.parametrize(
    "metadata",
    [{1: "a"}, {True: 1}, {None: 1}, {"nested": {2.5: 1}}, {"list": [{"ok": 1}, {3: "no"}]}],
)
def test_to_dict_rejects_metadata_keys_that_are_not_strings(metadata):
    """JSON would turn such keys into strings, so the metadata would not come back as it was."""
    problem = OptimizationProblem()
    problem.metadata = metadata
    with pytest.raises(OptimizationError, match="keys must be strings"):
        problem.to_dict()


def test_to_dict_rejects_non_finite_numbers():
    """NaN and infinite values cannot be serialized."""
    problem = OptimizationProblem()
    problem.continuous_var(name="x")
    problem.minimize(constant=float("inf"))
    with pytest.raises(OptimizationError, match="finite"):
        problem.to_dict()


def _bad(mutate):
    data = copy.deepcopy(_constrained().to_dict())
    mutate(data)
    return data


_CORRUPTIONS = {
    "format_other": lambda d: d.update(format="other"),
    "version_too_new": lambda d: d.update(version=SCHEMA_VERSION + 1),
    "version_not_int": lambda d: d.update(version="1"),
    "type_unknown": lambda d: d.update(type="Unknown"),
    "variables_missing": lambda d: d.pop("variables"),
    "status_unknown": lambda d: d.update(status="BROKEN"),
    "metadata_not_dict": lambda d: d.update(metadata=[]),
    "vartype_unknown": lambda d: d["variables"][0].update(vartype="STRING"),
    "lowerbound_bool": lambda d: d["variables"][0].update(lowerbound=True),
    "lowerbound_nan": lambda d: d["variables"][0].update(lowerbound=float("nan")),
    "lowerbound_unknown_string": lambda d: d["variables"][0].update(lowerbound="infinity"),
    "upperbound_nan_string": lambda d: d["variables"][0].update(upperbound="nan"),
    "variable_name_duplicated": lambda d: d["variables"].append(dict(d["variables"][0])),
    "objectives_empty": lambda d: d["objectives"].clear(),
    "objective_sense_unknown": lambda d: d["objectives"][0].update(sense="UP"),
    "linear_index_out_of_range": lambda d: d["objectives"][0]["linear"]["terms"].append([99, 1.0]),
    "linear_term_too_short": lambda d: d["objectives"][0]["linear"]["terms"].append([0]),
    "linear_representation_unknown": lambda d: d["objectives"][0]["linear"].update(
        representation="csc"
    ),
    "quadratic_term_too_short": lambda d: d["objectives"][0]["quadratic"]["terms"].append([0, 1]),
    "higher_order_2_not_allowed": lambda d: d["objectives"][0]["higher_order"].update(
        {"2": [[[0, 1], 1.0]]}
    ),
    "higher_order_term_of_wrong_order": lambda d: d["objectives"][0]["higher_order"].update(
        {"3": [[[0, 1], 1.0]]}
    ),
    "higher_order_key_not_number": lambda d: d["objectives"][0]["higher_order"].update({"x": []}),
    "higher_order_key_not_canonical": lambda d: d["objectives"][0]["higher_order"].update(
        {"03": []}
    ),
    "constraint_sense_is_not_a_name": lambda d: d["linear_constraints"][0].update(sense="<="),
    "constraint_rhs_missing": lambda d: d["linear_constraints"][0].pop("rhs"),
    "constraint_name_duplicated": lambda d: d["linear_constraints"].append(
        dict(d["linear_constraints"][0])
    ),
    # Duplicate terms are rejected, never overwritten or summed.
    "linear_term_duplicated": lambda d: d["objectives"][0]["linear"]["terms"].append([0, 5.0]),
    "quadratic_term_duplicated": lambda d: d["objectives"][0]["quadratic"]["terms"].append(
        [0, 1, 5.0]
    ),
    "higher_order_term_duplicated": lambda d: d["objectives"][0]["higher_order"]["3"].append(
        [[0, 1, 2], 5.0]
    ),
    # Indices must be ascending, as in the schema.
    "quadratic_indices_descending": lambda d: d["objectives"][0]["quadratic"]["terms"].append(
        [1, 0, 5.0]
    ),
    "higher_order_indices_descending": lambda d: d["objectives"][0]["higher_order"]["3"].append(
        [[2, 1, 0], 5.0]
    ),
}


@pytest.mark.parametrize("mutate", list(_CORRUPTIONS.values()), ids=list(_CORRUPTIONS))
def test_invalid_dictionaries_are_rejected(mutate):
    """Malformed input raises ``OptimizationError``, never a bare ``KeyError``/``TypeError``."""
    with pytest.raises(OptimizationError):
        problem_from_dict(_bad(mutate), BaseOptimizationProblem)


def test_not_a_dictionary_is_rejected():
    """Non-objects are rejected."""
    with pytest.raises(OptimizationError):
        problem_from_dict([], BaseOptimizationProblem)  # type: ignore[arg-type]


def test_ambiguous_type_name_is_rejected():
    """A subclass with the name of a built-in class makes the ``type`` field ambiguous."""

    # pylint: disable=redefined-outer-name
    class OptimizationProblem(qiskit_addon_opt_mapper.OptimizationProblem):
        """A user class that shadows the name of the built-in class."""

    data = qiskit_addon_opt_mapper.OptimizationProblem().to_dict()
    try:
        with pytest.raises(OptimizationError, match="ambiguous"):
            BaseOptimizationProblem.from_dict(data)
        # Choosing the class explicitly works.
        restored = qiskit_addon_opt_mapper.OptimizationProblem.from_dict(data)
        assert type(restored) is qiskit_addon_opt_mapper.OptimizationProblem
    finally:
        # The class stays a subclass until it is collected, which would affect other tests.
        del OptimizationProblem
        gc.collect()
    assert (
        type(BaseOptimizationProblem.from_dict(data)) is qiskit_addon_opt_mapper.OptimizationProblem
    )


def test_class_mismatch_is_rejected():
    """A concrete class refuses data of the other class."""
    with pytest.raises(OptimizationError, match="Cannot create"):
        OptimizationProblem.from_dict(_multi().to_dict())
    with pytest.raises(OptimizationError, match="Cannot create"):
        MultiObjectiveProblem.from_dict(_spin().to_dict())


@pytest.mark.parametrize("text", ["{not json", '{"format": NaN}', "{}"])
def test_invalid_json_is_rejected(text):
    """Invalid JSON text raises ``OptimizationError``."""
    with pytest.raises(OptimizationError):
        BaseOptimizationProblem.from_json(text)


@pytest.mark.parametrize("source", ["", "  [1]", "no_such_file.json"])
def test_string_that_is_not_json_is_read_as_a_missing_file(source):
    """A string that does not start with ``{`` is a path, and a bad path is an ``OptimizationError``."""
    with pytest.raises(OptimizationError, match="file path"):
        BaseOptimizationProblem.from_json(source)


def test_file_with_invalid_json_is_rejected(tmp_path):
    """The content of a file is validated like a JSON string."""
    path = tmp_path / "bad.json"
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(OptimizationError):
        BaseOptimizationProblem.from_json(path)


@pytest.mark.parametrize("leading", ["", "  \n"])
def test_json_with_byte_order_mark_is_read(tmp_path, leading):
    """A UTF-8 byte order mark, as Windows editors write it, is ignored in files and strings."""
    problem = _constrained()
    text = leading + problem.to_json()
    path = tmp_path / "bom.json"
    path.write_text(text, encoding="utf-8-sig")
    assert OptimizationProblem.from_json(path) == problem
    with path.open(encoding="utf-8") as file:
        assert OptimizationProblem.from_json(file) == problem
    assert OptimizationProblem.from_json("\ufeff" + text) == problem


def test_unreadable_file_object_is_rejected(tmp_path):
    """Errors while reading a file object are ``OptimizationError``, as documented."""
    path = tmp_path / "latin1.json"
    path.write_bytes(b'{"name": "\xe9"}')
    with path.open(encoding="utf-8") as file, pytest.raises(OptimizationError, match="Cannot read"):
        OptimizationProblem.from_json(file)
    with path.open("rb") as file, pytest.raises(OptimizationError, match="text mode"):
        OptimizationProblem.from_json(file)  # type: ignore[arg-type]
    with pytest.raises(OptimizationError, match="Cannot read"):
        OptimizationProblem.from_json(object())  # type: ignore[arg-type]


def test_from_dict_does_not_mutate_input():
    """The input dictionary is left untouched."""
    data = _constrained().to_dict()
    snapshot = copy.deepcopy(data)
    OptimizationProblem.from_dict(data)
    assert data == snapshot


# --------------------------------------------------------------------------------------- metadata


def _with_metadata(*, only_binary: bool = False, only_equalities: bool = False):
    """A problem with metadata, restricted to what the converter under test accepts."""
    problem = OptimizationProblem("meta")
    problem.binary_var("x")
    if only_binary:
        problem.binary_var("y")
    else:
        problem.integer_var(0, 3, "y")
    linear = {"x": 1, "y": 2}
    if not only_binary:
        problem.spin_var("s")
        linear["s"] = 1
    problem.minimize(linear=linear, quadratic={("x", "y"): 1})
    if not only_equalities:
        problem.linear_constraint({"x": 1, "y": 1}, "<=", 2, "le")
    problem.linear_constraint({"x": 1, "y": 1}, "==", 1, "eq")
    problem.metadata = {"source": "test", "nested": {"xs": [1, 2]}}
    return problem


_CONVERTERS = {
    "BinaryToLinearBinary": (converters.BinaryToLinearBinary, {"only_binary": True}),
    "BinaryToSpin": (converters.BinaryToSpin, {}),
    "SpinToBinary": (converters.SpinToBinary, {}),
    "EqualityToPenalty": (converters.EqualityToPenalty, {"only_equalities": True}),
    "InequalityToEquality": (converters.InequalityToEquality, {}),
    "IntegerToBinary": (converters.IntegerToBinary, {}),
    "LinearInequalityToPenalty": (converters.LinearInequalityToPenalty, {}),
    "MaximizeToMinimize": (converters.MaximizeToMinimize, {}),
    "MinimizeToMaximize": (converters.MinimizeToMaximize, {}),
    "OptimizationProblemToQubo": (converters.OptimizationProblemToQubo, {}),
    "OptimizationProblemToHubo": (converters.OptimizationProblemToHubo, {}),
}


@pytest.mark.parametrize(("converter", "kwargs"), list(_CONVERTERS.values()), ids=list(_CONVERTERS))
def test_converters_copy_metadata(converter, kwargs):
    """A converted problem carries the metadata of the original problem."""
    problem = _with_metadata(**kwargs)
    converted = converter().convert(problem)
    assert converted.metadata == problem.metadata
    if converted is not problem:
        # A converter that has nothing to do returns its input, otherwise the metadata is a copy.
        converted.metadata["nested"]["xs"].append(3)
        assert problem.metadata == {"source": "test", "nested": {"xs": [1, 2]}}


def test_substitute_variables_copies_metadata():
    """``substitute_variables`` keeps the metadata in the new problem, as a copy."""
    problem = _with_metadata()
    substituted = problem.substitute_variables(constants={"x": 1})
    assert substituted.metadata == problem.metadata
    assert substituted.metadata is not problem.metadata


def test_path_whose_name_starts_with_a_brace_is_read_as_a_file(tmp_path):
    """A ``Path`` is always a file, even if a string with the same text would be JSON."""
    problem = _constrained()
    path = tmp_path / "{problem}.json"
    problem.to_json(path)
    assert OptimizationProblem.from_json(path) == problem


def test_metadata_that_cannot_be_deep_copied_is_copied_shallowly():
    """Converters still work if the metadata holds, e.g., a lock, and share that object."""
    lock = threading.Lock()
    problem = _with_metadata()
    problem.metadata = {"lock": lock, "xs": [1]}
    substituted = problem.substitute_variables(constants={"x": 1})
    assert substituted.metadata == problem.metadata
    assert substituted.metadata is not problem.metadata
    assert substituted.metadata["lock"] is lock
    converted = converters.LinearInequalityToPenalty().convert(_with_metadata())
    assert converted.metadata == {"source": "test", "nested": {"xs": [1, 2]}}


def test_circular_metadata_is_rejected():
    """Metadata that contains itself is an ``OptimizationError``, not a ``RecursionError``."""
    problem = OptimizationProblem()
    metadata: dict = {}
    metadata["self"] = metadata
    problem.metadata = metadata
    with pytest.raises(OptimizationError, match="metadata"):
        problem.to_dict()


@pytest.mark.parametrize(
    ("key", "value"),
    [("constant", 10**400), ("constant", -(10**400)), ("constant", np.float64("inf"))],
)
def test_numbers_too_large_for_a_float_are_rejected(key, value):
    """Integers that overflow a float are rejected like infinite floats, when reading."""
    data = _constrained().to_dict()
    data["objectives"][0][key] = value
    with pytest.raises(OptimizationError, match="finite"):
        OptimizationProblem.from_dict(data)


def test_json_with_too_large_integers_is_rejected():
    """Integers in JSON that overflow a float, or that Python does not parse, are rejected."""
    text = _constrained().to_json()
    for digits in (400, 5000):
        bad = text.replace('"constant": 1.5', f'"constant": 1{"0" * digits}', 1)
        assert bad != text
        with pytest.raises(OptimizationError):
            OptimizationProblem.from_json(bad)


def test_deeply_nested_json_is_rejected():
    """Nesting deeper than the recursion limit is an ``OptimizationError``."""
    text = '{"metadata": ' + "[" * 100_000 + "]" * 100_000 + "}"
    with pytest.raises(OptimizationError, match="Invalid JSON"):
        OptimizationProblem.from_json(text)


def test_isclose_is_reflexive_with_nan():
    """Like ``==``, ``isclose`` says that a problem holding NaN is close to itself."""
    problem = OptimizationProblem()
    problem.continuous_var(name="x")
    problem.minimize(constant=float("nan"))
    assert problem == problem  # pylint: disable=comparison-with-itself
    assert problem.isclose(problem)


@pytest.mark.parametrize("key", ["variables", "linear_constraints", "quadratic_constraints"])
def test_empty_names_are_rejected(key):
    """An empty name would be replaced by a generated one, so it is rejected."""
    data = _constrained().to_dict()
    data[key][0]["name"] = ""
    with pytest.raises(OptimizationError, match="must not be empty"):
        OptimizationProblem.from_dict(data)


def test_clear_resets_metadata():
    """``clear`` deletes the metadata, as documented."""
    problem = _constrained()
    problem.clear()
    assert problem.metadata == {}


def test_higher_order_term_in_two_expressions_is_added():
    """A term that two ``higher_order`` entries hold keeps the sum of its coefficients."""
    for build in ("objective", "constraint"):
        problem = OptimizationProblem()
        problem.binary_var_list(3)
        higher_order = {3: {(0, 1, 2): 1.0}, 4: {(0, 1, 2): 2.0}}
        if build == "objective":
            problem.minimize(higher_order=higher_order)
            element = problem.objective
        else:
            problem.minimize()
            problem.higher_order_constraint(higher_order=higher_order, sense="<=", rhs=5)
            element = problem.higher_order_constraints[0]
        assert nonzero_terms(element) == {(0, 1, 2): 3.0}
        restored = OptimizationProblem.from_json(problem.to_json())
        assert restored == problem
        if build == "objective":
            assert restored.objective.evaluate([1, 1, 1]) == problem.objective.evaluate([1, 1, 1])


def test_higher_order_coefficients_that_cancel_out_are_dropped():
    """Coefficients that add up to zero leave no term."""
    problem = OptimizationProblem()
    problem.binary_var_list(3)
    problem.minimize(higher_order={3: {(0, 1, 2): 1.0}, 4: {(0, 1, 2): -1.0}})
    assert not nonzero_terms(problem.objective)
    assert problem.to_dict()["objectives"][0]["higher_order"] == {}


@pytest.mark.parametrize(
    "converter",
    [
        converters.BinaryToSpin,
        converters.SpinToBinary,
        converters.IntegerToBinary,
        converters.InequalityToEquality,
        converters.MaximizeToMinimize,
        converters.OptimizationProblemToQubo,
    ],
)
def test_converters_that_deep_copy_work_with_metadata_that_cannot_be_deep_copied(converter):
    """``copy.deepcopy`` of a problem falls back to a shallow copy of its metadata, too."""
    lock = threading.Lock()
    problem = _with_metadata()
    problem.maximize(linear={"x": 1, "y": 2})
    problem.metadata = {"lock": lock}
    converted = converter().convert(problem)
    assert converted.metadata["lock"] is lock


def test_deepcopy_copies_metadata_and_keeps_shared_references():
    """A deep copy has its own metadata, and objects shared with the problem stay shared."""
    problem = _constrained()
    shared = [1]
    problem.metadata = {"a": shared, "b": shared}
    copied = copy.deepcopy(problem)
    assert copied == problem
    assert copied.metadata == problem.metadata
    assert copied.metadata["a"] is copied.metadata["b"]
    assert copied.metadata["a"] is not shared
    assert copied.variables[0]._optimization_problem is copied  # pylint: disable=protected-access


def test_content_hash_is_stable_with_nan():
    """The content hash of an unchanged problem holding NaN does not change."""
    problem = OptimizationProblem()
    problem.continuous_var(name="x")
    problem.continuous_var(name="y")
    problem.minimize(linear={"x": float("nan")}, quadratic={("x", "y"): float("nan")})
    assert problem.hash_problem_data() == problem.hash_problem_data()


def test_zero_dimensional_array_rhs_is_serialized_and_hashed():
    """A right-hand side given as a 0-d array, e.g., from ``np.sum``, is a number."""
    problem = OptimizationProblem()
    problem.binary_var("a")
    problem.minimize(linear={"a": 1})
    problem.linear_constraint({"a": 1}, "<=", np.sum(np.array([0.5, 0.5])) * np.ones(()))
    problem.linear_constraint({"a": 1}, ">=", np.array(0))
    data = problem.to_dict()
    assert [c["rhs"] for c in data["linear_constraints"]] == [1.0, 0]
    restored = OptimizationProblem.from_dict(data)
    assert restored == problem
    assert restored.hash_problem_data() == problem.hash_problem_data()


@pytest.mark.parametrize("rhs", [np.array(1.0), np.array([1.0]), np.float64(1.0)])
def test_numpy_numbers_compare_hash_and_serialize_like_floats(rhs):
    """Right-hand sides given as numpy values behave like the plain number they hold."""
    problems = []
    for value in (rhs, 1.0 + 1e-12):
        problem = OptimizationProblem()
        problem.binary_var("a")
        problem.minimize(linear={"a": 1}, constant=np.float64(2.0))
        problem.linear_constraint({"a": 1}, "<=", value, "c")
        problems.append(problem)
    numpy_problem, float_problem = problems
    assert numpy_problem.isclose(float_problem)
    assert numpy_problem != float_problem
    restored = OptimizationProblem.from_dict(numpy_problem.to_dict())
    assert restored == numpy_problem
    assert restored.hash_problem_data() == numpy_problem.hash_problem_data()


@pytest.mark.parametrize(
    "metadata",
    [{"k": threading.Lock()}, {1: 2}, {"x": float("nan")}],
    ids=["not_json", "int_key", "nan"],
)
def test_from_dict_rejects_metadata_that_is_not_json_like(metadata):
    """Metadata that is read must be JSON-like, so that the problem can be written again."""
    data = OptimizationProblem().to_dict()
    data["metadata"] = metadata
    with pytest.raises(OptimizationError, match="metadata"):
        OptimizationProblem.from_dict(data)


def test_from_dict_normalizes_metadata_like_json():
    """Tuples in metadata that is read come back as lists, as after a JSON round trip."""
    data = OptimizationProblem().to_dict()
    data["metadata"] = {"nested": {"k": (1, 2)}}
    assert OptimizationProblem.from_dict(data).metadata == {"nested": {"k": [1, 2]}}


def test_empty_objective_name_is_rejected_only_with_several_objectives():
    """A multi-objective problem would rename an empty objective name, a single one does not."""
    data = _multi().to_dict()
    data["objectives"][0]["name"] = ""
    with pytest.raises(OptimizationError, match="must not be empty"):
        MultiObjectiveProblem.from_dict(data)
    single = _spin().to_dict()
    single["objectives"][0]["name"] = ""
    assert not OptimizationProblem.from_dict(single).objective.name


def test_non_printable_objective_name_warns():
    """Objective names are checked like variable and constraint names."""
    data = _spin().to_dict()
    data["objectives"][0]["name"] = "bad\nname"
    with pytest.warns(UserWarning, match="not printable"):
        OptimizationProblem.from_dict(data)
