# This code is a Qiskit project.
#
# (C) Copyright IBM 2025, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import math

import numpy as np
import pytest

# --- adjust imports to your package layout ---
from qiskit_addon_opt_mapper import OptimizationError
from qiskit_addon_opt_mapper.problems import (
    ObjSense,
    OptimizationObjective,
    OptimizationProblem,
    Representation,
)

# ---------------------------------------------


@pytest.fixture
def op3():
    op = OptimizationProblem()
    op.integer_var(-10.0, 10.0, "x0")
    op.integer_var(-10.0, 10.0, "x1")
    op.integer_var(-10.0, 10.0, "x2")
    return op


@pytest.fixture
def obj(op3):
    """Unnamed objective on op3 with a single linear term."""
    return OptimizationObjective(optimization_problem=op3, linear={0: 1.0}, sense=ObjSense.MINIMIZE)


def test_objective_multiple_higher_orders_eval_and_grad(op3):
    """
    Objective with linear + quadratic + {cubic, quartic} blocks via higher_orders.
    Verify value and gradient at a test point.
    """
    linear = {0: 1.5, 1: -2.0}
    quadratic = {(2, 2): 3.0}
    higher_orders = {
        3: {(0, 0, 1): 2.0},  # 2 * x0^2 * x1
        4: {(0, 1, 1, 2): -0.5},  # -0.5 * x0 * x1^2 * x2
    }

    obj = OptimizationObjective(
        optimization_problem=op3,
        constant=0.0,
        linear=linear,
        quadratic=quadratic,
        higher_order=higher_orders,  # multiple blocks style
        sense=ObjSense.MINIMIZE,
    )

    x = [2.0, 1.0, -1.0]

    # Value:
    # linear:    1.5*2 + (-2)*1 = 1
    # quadratic: 3 * (-1)^2 = 3
    # cubic:     2 * (2^2 * 1) = 8
    # quartic:  -0.5 * (2 * 1^2 * -1) = +1
    # total: 1 + 3 + 8 + 1 = 13
    expected_val = 13.0
    assert math.isclose(obj.evaluate(x), expected_val, rel_tol=1e-12, abs_tol=1e-12)

    # Gradient:
    # linear grad = [1.5, -2.0, 0]
    # quadratic grad = [0, 0, 6*x2] = [0, 0, -6]
    # cubic grad (2*x0^2*x1):
    #   [8, 8, 0]
    # quartic grad (-0.5*x0*x1^2*x2):
    #   d/dx0 = -0.5 * x1^2 * x2 = 0.5
    #   d/dx1 = -0.5 * 2*x0*x1*x2 = 2.0
    #   d/dx2 = -0.5 * x0*x1^2 = -1.0
    expected_grad = np.array(
        [
            1.5 + 8.0 + 0.5,  # = 10.0
            -2.0 + 8.0 + 2.0,  # = 8.0
            0.0 - 6.0 - 1.0,  # = -7.0
        ]
    )
    g = obj.evaluate_gradient(x)
    assert np.allclose(g, expected_grad)


def test_objective_default_name_is_empty(obj):
    """Default name is the empty string (unnamed objective)."""
    assert obj.name == ""


def test_objective_repr_str_unnamed_unchanged(obj):
    """repr/str of an unnamed objective are unchanged by the optional name."""
    assert repr(obj) == "<OptimizationObjective: minimize x0>"
    assert str(obj) == "minimize x0"


def test_objective_name_in_constructor(op3):
    """A name passed to the constructor is stored and appears as ``'name'`` suffix."""
    named = OptimizationObjective(
        optimization_problem=op3, linear={0: 1.0}, sense=ObjSense.MINIMIZE, name="cost"
    )
    assert named.name == "cost"
    assert repr(named) == "<OptimizationObjective: minimize x0 'cost'>"
    assert str(named) == "minimize x0 'cost'"


def test_objective_name_no_setter(op3):
    """The name property has no setter: assignment raises AttributeError."""
    named = OptimizationObjective(
        optimization_problem=op3, linear={0: 1.0}, sense=ObjSense.MINIMIZE, name="cost"
    )
    with pytest.raises(AttributeError):
        named.name = "other"  # type: ignore[misc]


def test_obj_sense_convert_min_variants():
    """ObjSense.convert maps all MINIMIZE spellings correctly."""
    assert ObjSense.convert("min") is ObjSense.MINIMIZE
    assert ObjSense.convert("MIN") is ObjSense.MINIMIZE
    assert ObjSense.convert("Minimize") is ObjSense.MINIMIZE
    assert ObjSense.convert("minimize") is ObjSense.MINIMIZE


def test_obj_sense_convert_max_variants():
    """ObjSense.convert maps all MAXIMIZE spellings correctly."""
    assert ObjSense.convert("max") is ObjSense.MAXIMIZE
    assert ObjSense.convert("MAXIMIZE") is ObjSense.MAXIMIZE
    assert ObjSense.convert("Maximize") is ObjSense.MAXIMIZE
    assert ObjSense.convert("maximize") is ObjSense.MAXIMIZE


def test_obj_sense_convert_idempotent():
    """ObjSense.convert is idempotent on ObjSense members."""
    assert ObjSense.convert(ObjSense.MINIMIZE) is ObjSense.MINIMIZE
    assert ObjSense.convert(ObjSense.MAXIMIZE) is ObjSense.MAXIMIZE


def test_obj_sense_convert_invalid_uppercases_message():
    """An invalid string raises OptimizationError with the *uppercased* input in the message."""
    with pytest.raises(OptimizationError, match="MINIMUM"):
        ObjSense.convert("Minimum")


def test_obj_sense_convert_non_string_raises():
    """A non-string, non-ObjSense argument raises OptimizationError (not AttributeError)."""
    with pytest.raises(OptimizationError):
        ObjSense.convert(42)  # type: ignore[arg-type]


def test_obj_sense_convert_via_sense_alias():
    """OptimizationObjective.Sense.convert is reachable, mirroring Constraint.Sense.convert."""
    assert OptimizationObjective.Sense.convert("max") is ObjSense.MAXIMIZE


def test_minimize_name_parameter():
    """minimize(name=...) sets the name and it surfaces in repr/str of the problem."""
    p = OptimizationProblem()
    p.binary_var("x")
    p.minimize(linear={"x": 1}, name="cost")
    assert p.objective.name == "cost"
    assert "minimize x 'cost'" in repr(p)
    assert "minimize x 'cost'" in str(p)


def test_maximize_name_parameter():
    """maximize(name=...) sets the name and it surfaces in repr/str of the problem."""
    p = OptimizationProblem()
    p.binary_var("x")
    p.maximize(linear={"x": 1}, name="profit")
    assert p.objective.name == "profit"
    assert "maximize x 'profit'" in repr(p)
    assert "maximize x 'profit'" in str(p)


def test_minimize_positional_args_unchanged(op3):
    """Positional-argument call sites (converter style) are unaffected by the new name= param."""
    op3.minimize(0.0, {0: 1.0}, {}, None)
    assert op3.objective.name == ""
    assert str(op3.objective) == "minimize x0"


def test_render_public_method(op3):
    """render() is public and produces the same output as str() for unnamed and named objectives."""
    op3.minimize(linear={0: 1.0})
    assert op3.objective.render() == str(op3.objective)

    op3.minimize(linear={0: 1.0}, name="cost")
    assert op3.objective.render() == "minimize x0 'cost'"


@pytest.mark.parametrize(
    "linear_rep,quadratic_rep",
    [
        (Representation.DENSE, Representation.DENSE),
        (Representation.COO, Representation.COO),
        (Representation.DOK, Representation.DOK),
        (Representation.CSR, Representation.CSR),
        (Representation.DENSE, Representation.CSR),
        (Representation.COO, Representation.DENSE),
        (Representation.CSR, Representation.CSC),
        # Representation.CSC is intentionally absent for the linear side: csc_array
        # has no 1-D form, so LinearExpression(..., representation=Representation.CSC)
        # raises OptimizationError.
    ],
)
def test_evaluate_shape_guard_does_not_spuriously_fire_for_non_dense(
    op3, linear_rep, quadratic_rep
):
    """evaluate()/evaluate_gradient()'s (n,)/(n,n) shape guard passes for any representation."""
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear={0: 1.0},
        quadratic={(1, 2): 2.0},
        sense=ObjSense.MINIMIZE,
        linear_representation=linear_rep,
        quadratic_representation=quadratic_rep,
    )
    assert obj.linear.representation == linear_rep
    assert obj.quadratic.representation == quadratic_rep

    x = [1.0, 2.0, 3.0]
    assert obj.evaluate(x) == pytest.approx(13.0)
    assert np.allclose(obj.evaluate_gradient(x), [1.0, 6.0, 4.0])


@pytest.mark.parametrize(
    "linear_rep,quadratic_rep",
    [
        (Representation.DENSE, Representation.DENSE),
        (Representation.COO, Representation.COO),
        (Representation.DOK, Representation.DOK),
        (Representation.CSR, Representation.CSR),
    ],
)
def test_evaluate_shape_guard_fires_for_stale_expressions(op3, linear_rep, quadratic_rep):
    """evaluate()/evaluate_gradient() raise once a variable is added after the objective

    was built, for every representation (negative control for the shape guard).
    """
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear={0: 1.0},
        quadratic={(1, 2): 2.0},
        sense=ObjSense.MINIMIZE,
        linear_representation=linear_rep,
        quadratic_representation=quadratic_rep,
    )

    op3.integer_var(-10.0, 10.0, "x3")
    x = [1.0, 2.0, 3.0, 4.0]

    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate(x)
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate_gradient(x)


@pytest.mark.parametrize(
    "linear_rep,quadratic_rep",
    [
        (Representation.COO, Representation.COO),
        (Representation.DOK, Representation.DOK),
        (Representation.CSR, Representation.CSR),
        (Representation.CSR, Representation.CSC),
    ],
)
def test_linear_quadratic_setters_preserve_representation(op3, linear_rep, quadratic_rep):
    """Reassigning `linear`/`quadratic` through their public setters keeps the representation.

    Regression test: the setters used to always rebuild a DENSE-represented expression,
    silently downgrading a non-default representation on every reassignment (e.g. via
    `_FlipProblemSense`).
    """
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear={0: 1.0},
        quadratic={(1, 2): 2.0},
        sense=ObjSense.MINIMIZE,
        linear_representation=linear_rep,
        quadratic_representation=quadratic_rep,
    )

    obj.linear = {0: 3.0}
    obj.quadratic = {(1, 2): 4.0}

    assert obj.linear.representation == linear_rep
    assert obj.quadratic.representation == quadratic_rep
    assert obj.linear.to_dict() == {0: 3.0}
    assert obj.quadratic.to_dict() == {(1, 2): 4.0}


def test_batched_evaluate_matches_looped_scalar(op3):
    """evaluate() on 2-D x returns one value per row, matching a per-row loop."""
    linear = {0: 1.5, 1: -2.0}
    quadratic = {(2, 2): 3.0}
    higher_orders = {3: {(0, 0, 1): 2.0}}
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear=linear,
        quadratic=quadratic,
        higher_order=higher_orders,
        sense=ObjSense.MINIMIZE,
    )

    rng = np.random.default_rng(7)
    x_batch = rng.random((5, 3))

    batched = obj.evaluate(x_batch)
    looped = np.array([obj.evaluate(row) for row in x_batch])

    assert isinstance(batched, np.ndarray)
    assert batched.shape == (5,)
    np.testing.assert_allclose(batched, looped)


def test_batched_evaluate_gradient_matches_looped_scalar(op3):
    """evaluate_gradient() on 2-D x returns one gradient row per sample."""
    linear = {0: 1.5, 1: -2.0}
    quadratic = {(2, 2): 3.0}
    higher_orders = {3: {(0, 0, 1): 2.0}}
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear=linear,
        quadratic=quadratic,
        higher_order=higher_orders,
        sense=ObjSense.MINIMIZE,
    )

    rng = np.random.default_rng(8)
    x_batch = rng.random((5, 3))

    batched = obj.evaluate_gradient(x_batch)
    looped = np.array([obj.evaluate_gradient(row) for row in x_batch])

    assert batched.shape == (5, 3)
    np.testing.assert_allclose(batched, looped)


def test_batched_evaluate_single_sample_matches_1d(op3):
    obj = OptimizationObjective(optimization_problem=op3, linear={0: 1.0}, sense=ObjSense.MINIMIZE)
    x = np.array([1.0, 2.0, 3.0])
    batched = obj.evaluate(x.reshape(1, 3))
    assert batched.shape == (1,)
    assert batched[0] == pytest.approx(obj.evaluate(x))


def test_evaluate_shape_guard_fires_for_stale_quadratic_only(op3):
    """The guard catches a stale quadratic even when the linear part has the right size."""
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear={0: 1.0},
        quadratic={(1, 2): 2.0},
        sense=ObjSense.MINIMIZE,
    )
    op3.integer_var(-10.0, 10.0, "x3")
    obj.linear = {0: 1.0}  # rebuilt with the new variable count; quadratic stays (3, 3)
    assert obj.linear.coefficients.shape == (4,)
    assert obj.quadratic.coefficients.shape == (3, 3)

    x = [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate(x)
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate_gradient(x)


@pytest.mark.parametrize("x", [1.0, np.float64(1.0), np.array(1.0)])
def test_evaluate_scalar_input_raises_optimization_error(obj, x):
    """A 0-D input fails the shape guard instead of raising an IndexError."""
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate(x)
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        obj.evaluate_gradient(x)


def test_evaluate_scalar_input_raises_for_problem_without_variables():
    """A 0-D input fails the shape guard even when the problem has no variables."""
    op = OptimizationProblem()
    op.minimize()
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        op.objective.evaluate(1.0)
    with pytest.raises(OptimizationError, match="shape of the objective function"):
        op.objective.evaluate_gradient(1.0)


def test_batched_evaluate_empty_batch(op3):
    """An empty (0, n_vars) batch returns empty results with the batched shapes."""
    obj = OptimizationObjective(
        optimization_problem=op3,
        linear={0: 1.5, 1: -2.0},
        quadratic={(2, 2): 3.0},
        higher_order={3: {(0, 0, 1): 2.0}},
        sense=ObjSense.MINIMIZE,
    )
    x_batch = np.empty((0, 3))

    values = obj.evaluate(x_batch)
    grad = obj.evaluate_gradient(x_batch)
    assert values.shape == (0,)
    assert values.dtype == np.float64
    assert grad.shape == (0, 3)
    assert grad.dtype == np.float64


def test_non_printable_name_warns():
    """minimize/maximize emit a UserWarning for non-printable objective names."""
    p = OptimizationProblem()
    p.binary_var("x")
    with pytest.warns(UserWarning, match="Objective name is not printable"):
        p.minimize(linear={"x": 1}, name="bad\nname")
    with pytest.warns(UserWarning, match="Objective name is not printable"):
        p.maximize(linear={"x": 1}, name="bad\nname")
