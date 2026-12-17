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
import io
import json

import pytest
from qiskit_addon_opt_mapper import (
    INFINITY,
    BaseOptimizationProblem,
    MultiObjectiveProblem,
    OptimizationError,
    OptimizationProblem,
)
from qiskit_addon_opt_mapper.problems import ObjSense, Representation
from qiskit_addon_opt_mapper.utils.serialization import (
    FORMAT,
    SCHEMA_VERSION,
    problem_from_dict,
    problem_to_dict,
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


def test_schema_identifiers_are_stable():
    """The ``format`` and ``version`` of written payloads are part of the data contract."""
    data = OptimizationProblem().to_dict()
    assert data["format"] == "qiskit_opt_mapper.problem"
    assert data["version"] == 1
    assert data["format"] == FORMAT
    assert data["version"] == SCHEMA_VERSION


def test_dict_round_trip(problem):
    """``from_dict(to_dict(p)) == p``, both through the base class and the concrete class."""
    data = problem.to_dict()
    assert BaseOptimizationProblem.from_dict(data) == problem
    restored = type(problem).from_dict(data)
    assert restored == problem
    assert type(restored) is type(problem)
    assert restored.to_dict() == data
    assert restored.metadata == problem.metadata


def test_json_round_trip(problem):
    """The dictionary is JSON-compatible and survives a JSON cycle."""
    assert json.loads(json.dumps(problem.to_dict())) == problem.to_dict()
    restored = type(problem).from_json(problem.to_json())
    assert restored == problem
    assert restored.metadata == problem.metadata


def test_json_file_and_buffer(problem, tmp_path):
    """JSON can be written to and read from paths and file-like objects."""
    path = tmp_path / "problem.json"
    assert problem.to_json(path) is None
    assert type(problem).from_json(path) == problem
    assert type(problem).from_json(str(path)) == problem

    buffer = io.StringIO()
    problem.to_json(buffer)
    buffer.seek(0)
    assert type(problem).from_json(buffer) == problem


def test_full_fidelity_of_constrained_problem():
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


def test_status_is_serialized():
    """An infeasible status is restored."""
    problem = OptimizationProblem()
    problem.binary_var("x")
    problem.linear_constraint({"x": 1}, "==", 1)
    infeasible = problem.substitute_variables(constants={"x": 0})
    assert infeasible.status == OptimizationProblem.Status.INFEASIBLE
    restored = OptimizationProblem.from_dict(infeasible.to_dict())
    assert restored.status == OptimizationProblem.Status.INFEASIBLE
    assert restored == infeasible


# ------------------------------------------------------------------------------------- equality


def test_equality_ignores_representation():
    """The same problem with different storage representations is equal."""
    problems = []
    for rep in (Representation.DENSE, Representation.CSR, Representation.DOK):
        problem = OptimizationProblem("p")
        problem.binary_var_list(3)
        problem.minimize(
            linear=[1, 0, 2],
            quadratic={(0, 1): 1},
            linear_representation=rep,
            quadratic_representation=rep,
        )
        problems.append(problem)
    assert problems[0] == problems[1] == problems[2]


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


def test_equality_is_exact():
    """``==`` does not tolerate even tiny numerical differences."""
    base, shifted = _perturbed(1e-12)
    assert base != shifted
    assert base == _perturbed(0.0)[1]


def test_isclose_tolerance():
    """``isclose`` accepts differences within the tolerance in every kind of number."""
    base, shifted = _perturbed(1e-9)
    assert base.isclose(shifted)
    assert shifted.isclose(base)
    assert not base.isclose(_perturbed(1e-5)[1])
    assert base.isclose(_perturbed(1e-5)[1], rel_tol=1e-3, abs_tol=1e-3)
    assert not base.isclose(shifted, rel_tol=0.0, abs_tol=0.0)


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


def test_equality_detects_differences():
    """Every kind of element takes part in the comparison."""
    reference = _constrained()
    assert reference == _constrained()

    def changed(mutate):
        other = _constrained()
        mutate(other)
        return other

    assert reference != changed(lambda p: setattr(p, "name", "other"))
    assert reference != changed(lambda p: setattr(p.get_variable("b"), "upperbound", 6))
    assert reference != changed(lambda p: setattr(p.objective, "constant", 9.0))
    assert reference != changed(lambda p: setattr(p.objective, "_name", "z"))
    assert reference != changed(lambda p: p.linear_constraints[0].linear.__setitem__("a", 7))
    assert reference != changed(lambda p: setattr(p.linear_constraints[0], "rhs", 5))
    assert reference != changed(lambda p: setattr(p.quadratic_constraints[0], "sense", "<="))
    assert reference != changed(lambda p: p.remove_higher_order_constraint(0))
    assert reference != changed(
        lambda p: setattr(p, "_status", OptimizationProblem.Status.INFEASIBLE)
    )


def test_equality_across_classes_and_types():
    """Single- and multi-objective problems are never equal, and other types are not problems."""
    assert OptimizationProblem() != MultiObjectiveProblem()
    assert OptimizationProblem() != "problem"
    assert OptimizationProblem().__eq__(1) is NotImplemented


def test_equal_problems_have_equal_hashes(problem):
    """The hash is consistent with ``==``, also across storage representations."""
    restored = type(problem).from_dict(problem.to_dict())
    assert restored == problem
    assert hash(restored) == hash(problem)
    assert len({problem, restored}) == 1
    assert {problem: "value"}[restored] == "value"


def test_hash_ignores_representation_and_zero_coefficients():
    """Everything that ``==`` ignores must not change the hash."""
    problems = []
    for rep in (Representation.DENSE, Representation.CSR, Representation.DOK):
        problem = OptimizationProblem("p")
        problem.binary_var_list(3)
        problem.minimize(
            linear=[1, 0, 2],
            quadratic={(0, 1): 1, (1, 2): 0},
            linear_representation=rep,
            quadratic_representation=rep,
        )
        problems.append(problem)
    assert problems[0] == problems[1] == problems[2]
    assert len({hash(p) for p in problems}) == 1

    ints, floats = OptimizationProblem(), OptimizationProblem()
    for p, value in ((ints, 1), (floats, 1.0)):
        p.integer_var(0, 5, "x")
        p.minimize(constant=value, linear={"x": value})
        p.linear_constraint({"x": value}, "<=", value)
    assert ints == floats
    assert hash(ints) == hash(floats)


def test_metadata_does_not_affect_equality_or_hash():
    """Free-form metadata takes part in neither ``==``, ``isclose`` nor ``hash``."""
    first, second = _constrained(), _constrained()
    second.metadata = {"other": [1, 2], "unhashable": {"a": {"b": []}}}
    assert first.metadata != second.metadata
    assert first == second
    assert first.isclose(second)
    assert hash(first) == hash(second)
    assert len({first, second}) == 1
    second.metadata = {}
    assert first == second


def test_metadata_that_json_changes_still_round_trips_equal():
    """Metadata is normalized by JSON (tuples become lists), which does not affect ``==``."""
    problem = OptimizationProblem()
    problem.metadata = {"point": (1, 2)}
    restored = OptimizationProblem.from_dict(problem.to_dict())
    assert restored == problem
    assert restored.metadata == {"point": [1, 2]}


def test_hash_covers_variables_and_constraints():
    """Changing a variable or a constraint changes the hash."""
    reference = _constrained()

    def changed(mutate):
        other = _constrained()
        mutate(other)
        return other

    variants = [
        changed(lambda p: setattr(p.get_variable("b"), "upperbound", 6)),
        changed(lambda p: p.integer_var(0, 1, "extra")),
        changed(lambda p: p.linear_constraints[0].linear.__setitem__("a", 7)),
        changed(lambda p: setattr(p.linear_constraints[0], "rhs", 5)),
        changed(lambda p: setattr(p.quadratic_constraints[0], "sense", "<=")),
        changed(lambda p: p.remove_higher_order_constraint(0)),
        changed(lambda p: p.linear_constraint({"a": 1}, "==", 0, "new")),
        changed(lambda p: setattr(p.objective, "constant", 9.0)),
    ]
    assert all(variant != reference for variant in variants)
    assert all(hash(variant) != hash(reference) for variant in variants)


def test_metadata_is_cleared_and_validated():
    """``clear`` resets metadata, and only dictionaries are accepted."""
    problem = OptimizationProblem()
    problem.metadata["k"] = 1
    problem.clear()
    assert not problem.metadata
    with pytest.raises(OptimizationError):
        problem.metadata = [1]  # type: ignore[assignment]


# ------------------------------------------------------------------------------------- errors


def test_to_dict_rejects_bad_metadata():
    """Non-JSON metadata is reported when serializing."""
    problem = OptimizationProblem()
    problem.metadata = {"x": object()}
    with pytest.raises(OptimizationError, match="metadata"):
        problem.to_dict()
    problem.metadata = {"x": float("nan")}
    with pytest.raises(OptimizationError, match="metadata"):
        problem.to_json()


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


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(format="other"),
        lambda d: d.update(version=SCHEMA_VERSION + 1),
        lambda d: d.update(version="1"),
        lambda d: d.update(type="Unknown"),
        lambda d: d.pop("variables"),
        lambda d: d.update(status="BROKEN"),
        lambda d: d.update(metadata=[]),
        lambda d: d["variables"][0].update(vartype="STRING"),
        lambda d: d["variables"][0].update(lowerbound=True),
        lambda d: d["variables"][0].update(lowerbound=float("nan")),
        lambda d: d["variables"].append(dict(d["variables"][0])),
        lambda d: d["objectives"].clear(),
        lambda d: d["objectives"][0].update(sense="UP"),
        lambda d: d["objectives"][0]["linear"]["terms"].append([99, 1.0]),
        lambda d: d["objectives"][0]["linear"]["terms"].append([0]),
        lambda d: d["objectives"][0]["linear"].update(representation="csc"),
        lambda d: d["objectives"][0]["quadratic"]["terms"].append([0, 1]),
        lambda d: d["objectives"][0]["higher_order"].update({"2": [[[0, 1], 1.0]]}),
        lambda d: d["objectives"][0]["higher_order"].update({"3": [[[0, 1], 1.0]]}),
        lambda d: d["objectives"][0]["higher_order"].update({"x": []}),
        lambda d: d["linear_constraints"][0].update(sense="<="),
        lambda d: d["linear_constraints"][0].pop("rhs"),
        lambda d: d["linear_constraints"].append(dict(d["linear_constraints"][0])),
    ],
)
def test_invalid_dictionaries_are_rejected(mutate):
    """Malformed input raises ``OptimizationError``, never a bare ``KeyError``/``TypeError``."""
    with pytest.raises(OptimizationError):
        problem_from_dict(_bad(mutate))


def test_not_a_dictionary_is_rejected():
    """Non-objects are rejected."""
    with pytest.raises(OptimizationError):
        problem_from_dict([])  # type: ignore[arg-type]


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


def test_from_dict_does_not_mutate_input():
    """The input dictionary is left untouched."""
    data = _constrained().to_dict()
    snapshot = copy.deepcopy(data)
    OptimizationProblem.from_dict(data)
    assert data == snapshot


def test_module_functions_match_methods():
    """The module-level functions are what the methods call."""
    problem = _constrained()
    assert problem_to_dict(problem) == problem.to_dict()
