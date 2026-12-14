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

"""Test from_gurobipy and to_gurobipy"""

import unittest
import unittest.mock
from os import path
from tempfile import TemporaryDirectory

import qiskit_addon_opt_mapper.optionals as _optionals
from qiskit_addon_opt_mapper.exceptions import OptimizationError
from qiskit_addon_opt_mapper.problems import Constraint, OptimizationProblem, Representation
from qiskit_addon_opt_mapper.translators.gurobipy import from_gurobipy, to_gurobipy

from ..optimization_test_case import OptimizationTestCase


class TestGurobiTranslator(OptimizationTestCase):
    """Test from_gurobipy and to_gurobipy"""

    @unittest.skipIf(not _optionals.HAS_GUROBIPY, "Gurobi not available.")
    def test_from_and_to(self):
        """test from_gurobipy and to_gurobipy"""
        q_p = OptimizationProblem("test")
        q_p.binary_var(name="x")
        q_p.integer_var(name="y", lowerbound=-2, upperbound=4)
        q_p.continuous_var(name="z", lowerbound=-1.5, upperbound=3.2)
        q_p.minimize(
            constant=1,
            linear={"x": 1, "y": 2},
            quadratic={("x", "y"): -1, ("z", "z"): 2},
        )
        q_p.linear_constraint({"x": 2, "z": -1}, "==", 1)
        q_p.quadratic_constraint({"x": 2, "z": -1}, {("y", "z"): 3}, "==", 1)
        q_p2 = from_gurobipy(to_gurobipy(q_p))
        self.assertEqual(q_p.prettyprint(), q_p2.prettyprint())

        # pylint: disable=import-error
        import gurobipy as gp

        mod = gp.Model("test")
        x = mod.addVar(vtype=gp.GRB.BINARY, name="x")
        y = mod.addVar(vtype=gp.GRB.INTEGER, lb=-2, ub=4, name="y")
        z = mod.addVar(vtype=gp.GRB.CONTINUOUS, lb=-1.5, ub=3.2, name="z")
        mod.setObjective(1 + x + 2 * y - x * y + 2 * z * z)
        mod.addConstr(2 * x - z == 1, name="c0")
        mod.addConstr(2 * x - z + 3 * y * z == 1, name="q0")

        q_mod = to_gurobipy(q_p)
        with TemporaryDirectory() as tmpdir:
            file_name = path.join(tmpdir, "mod.lp")
            q_mod.write(file_name)
            with open(file_name, encoding="utf-8") as file:
                q_mod_str = file.read()

            file_name = path.join(tmpdir, "mod2.lp")
            mod.write(file_name)
            with open(file_name, encoding="utf-8") as file:
                mod_str = file.read()
        self.assertEqual(q_mod_str, mod_str)

        with self.assertRaises(OptimizationError):
            mod = gp.Model()
            mod.addVar(vtype=gp.GRB.SEMIINT, lb=1, name="x")
            _ = from_gurobipy(mod)

        with self.assertRaises(OptimizationError):
            mod = gp.Model()
            x = mod.addVar(vtype=gp.GRB.BINARY, name="x")
            y = mod.addVar(vtype=gp.GRB.BINARY, name="y")
            mod.addConstr((x == 1) >> (x + y <= 1))
            _ = from_gurobipy(mod)

        # test from_gurobipy without explicit variable names
        mod = gp.Model()
        x = mod.addVar(vtype=gp.GRB.BINARY)
        y = mod.addVar(vtype=gp.GRB.CONTINUOUS)
        z = mod.addVar(vtype=gp.GRB.INTEGER)
        mod.setObjective(x + y + z + x * y + y * z + x * z)
        mod.addConstr(x + y == z)  # linear EQ
        mod.addConstr(x + y >= z)  # linear GE
        mod.addConstr(x + y <= z)  # linear LE
        mod.addConstr(x * y == z)  # quadratic EQ
        mod.addConstr(x * y >= z)  # quadratic GE
        mod.addConstr(x * y <= z)  # quadratic LE
        q_p = from_gurobipy(mod)
        var_names = [v.name for v in q_p.variables]
        self.assertListEqual(var_names, ["C0", "C1", "C2"])
        senses = [Constraint.Sense.EQ, Constraint.Sense.GE, Constraint.Sense.LE]
        for i, c in enumerate(q_p.linear_constraints):
            self.assertDictEqual(c.linear.to_dict(use_name=True), {"C0": 1, "C1": 1, "C2": -1})
            self.assertEqual(c.rhs, 0)
            self.assertEqual(c.sense, senses[i])
        for i, c in enumerate(q_p.quadratic_constraints):
            self.assertEqual(c.rhs, 0)
            self.assertDictEqual(c.linear.to_dict(use_name=True), {"C2": -1})
            self.assertDictEqual(c.quadratic.to_dict(use_name=True), {("C0", "C1"): 1})
            self.assertEqual(c.sense, senses[i])

    @unittest.skipIf(not _optionals.HAS_GUROBIPY, "Gurobi not available.")
    def test_all_zero_constraints_with_rhs_zero_are_skipped(self):
        """test that all-zero constraints with rhs == 0 are skipped in to_gurobipy"""
        q_p = OptimizationProblem("test")
        q_p.binary_var(name="x")
        q_p.linear_constraint(sense="==", rhs=0.0)
        q_p.quadratic_constraint(sense="==", rhs=0.0)
        mod = to_gurobipy(q_p)
        mod.update()
        self.assertEqual(mod.NumConstrs, 0)
        self.assertEqual(mod.NumQConstrs, 0)

    @unittest.skipIf(not _optionals.HAS_GUROBIPY, "Gurobi not available.")
    def test_from_gurobipy_raises_on_unsupported_objective_type(self):
        """from_gurobipy() raises OptimizationError for an objective that is neither
        a LinExpr nor a QuadExpr (e.g. a nonlinear NLExpr or any other object)."""
        # pylint: disable=import-error
        import gurobipy as gp

        mod = gp.Model()
        mod.addVar(vtype=gp.GRB.BINARY, name="x")
        # gurobipy.Model is a C-extension type, so getObjective can't be monkeypatched on the
        # instance; patch the class method instead.
        with (
            unittest.mock.patch.object(gp.Model, "getObjective", lambda self: object()),
            self.assertRaises(OptimizationError),
        ):
            _ = from_gurobipy(mod)

    @unittest.skipIf(not _optionals.HAS_GUROBIPY, "Gurobi not available.")
    def test_to_gurobipy_dense_round_trip_empty_terms(self):
        """to_gurobipy() handles a problem whose linear/quadratic terms are all-zero and
        explicitly stored with the DENSE representation (no AttributeError on .nnz). The
        quadratic default would pick a sparse representation for empty terms, so DENSE is
        requested explicitly. The all-zero, rhs == 0 constraints are intentionally dropped by
        to_gurobipy (see test_all_zero_constraints_with_rhs_zero_are_skipped), so they do not
        survive the round trip."""
        q_p = OptimizationProblem("test")
        q_p.binary_var(name="x")
        q_p.binary_var(name="y")
        q_p.minimize(linear={}, quadratic={}, quadratic_representation=Representation.DENSE)
        q_p.linear_constraint(linear={}, sense="<=", rhs=0.0)
        q_p.quadratic_constraint(
            linear={},
            quadratic={},
            sense="<=",
            rhs=0.0,
            quadratic_representation=Representation.DENSE,
        )
        self.assertEqual(q_p.objective.linear.representation, Representation.DENSE)
        self.assertEqual(q_p.objective.quadratic.representation, Representation.DENSE)
        self.assertEqual(q_p.linear_constraints[0].linear.representation, Representation.DENSE)
        self.assertEqual(q_p.quadratic_constraints[0].linear.representation, Representation.DENSE)
        self.assertEqual(
            q_p.quadratic_constraints[0].quadratic.representation, Representation.DENSE
        )

        q_p2 = from_gurobipy(to_gurobipy(q_p))
        self.assertEqual([v.name for v in q_p2.variables], [v.name for v in q_p.variables])
        self.assertEqual(q_p2.objective.constant, q_p.objective.constant)
        self.assertEqual(len(q_p2.linear_constraints), 0)
        self.assertEqual(len(q_p2.quadratic_constraints), 0)

    @unittest.skipIf(not _optionals.HAS_GUROBIPY, "Gurobi not available.")
    def test_to_gurobipy_dense_default_round_trip_nonempty_terms(self):
        """to_gurobipy() round-trips a problem with non-zero linear/quadratic terms stored with
        the DENSE-by-default representation."""
        q_p = OptimizationProblem("test")
        q_p.binary_var(name="x")
        q_p.integer_var(name="y", lowerbound=-2, upperbound=4)
        q_p.minimize(linear={"x": 1, "y": 2}, quadratic={("x", "y"): -1})
        q_p.linear_constraint(linear={"x": 2, "y": -1}, sense="==", rhs=1.0)
        q_p.quadratic_constraint(linear={"x": 2}, quadratic={("x", "y"): 3}, sense="<=", rhs=1.0)

        q_p2 = from_gurobipy(to_gurobipy(q_p))
        self.assertEqual(q_p.prettyprint(), q_p2.prettyprint())


if __name__ == "__main__":
    unittest.main()
