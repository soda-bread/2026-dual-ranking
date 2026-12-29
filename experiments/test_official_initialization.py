"""Every population-based method starts from the Off-MOO-Bench initial population."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from pymoo.core.problem import Problem

from src.official_initialization import (
    nds_order,
    official_initial_population,
    upstream_lhs,
)
from src.offline_moo_adapter import ensure_offline_moo_on_path


def _upstream_sampling(x, y, pop_size, seed):
    """``Solver._get_sampling`` of upstream, called as its experiments call it."""

    ensure_offline_moo_on_path()
    from off_moo_baselines.mo_solver.base import Solver

    solver = Solver(n_gen=1, pop_init_method="nds", batch_size=pop_size)
    solver.pop_size = pop_size
    np.random.seed(seed)
    return solver._get_sampling(x, y)


class OfficialInitialPopulationTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem(
            n_var=3, n_obj=2, xl=np.array([0.0, -5.0, 2.0]), xu=np.array([1.0, 5.0, 4.0])
        )
        rng = np.random.default_rng(0)
        self.x = self.problem.xl + rng.random((12, 3)) * (self.problem.xu - self.problem.xl)
        self.y = rng.random((12, 2))

    def _unit(self, x):
        return (x - self.problem.xl) / (self.problem.xu - self.problem.xl)

    def test_enough_rows_give_the_first_rows_in_front_order(self):
        initial = official_initial_population(self.problem, self.x, self.y, 5, 1)
        np.testing.assert_array_equal(initial, self.x[nds_order(self.y, 5)])
        np.testing.assert_allclose(
            self._unit(initial), _upstream_sampling(self._unit(self.x), self.y, 5, 1)
        )
        # The seed only enters the fill-up rows.
        np.testing.assert_array_equal(
            initial, official_initial_population(self.problem, self.x, self.y, 5, 2)
        )
        # No row dominates the first one.
        first = self.y[nds_order(self.y, 1)[0]]
        dominating = np.all(self.y <= first, axis=1) & np.any(self.y < first, axis=1)
        self.assertFalse(dominating.any())

    def test_a_shortage_is_filled_with_the_rows_of_upstream_lhs(self):
        initial = official_initial_population(self.problem, self.x, self.y, 20, 7)
        self.assertEqual(initial.shape, (20, 3))
        np.testing.assert_array_equal(initial[:12], self.x[nds_order(self.y, 20)])
        # Upstream fills the unit cube that it searches; here the cube is the
        # box of the problem.
        np.testing.assert_allclose(
            self._unit(initial), _upstream_sampling(self._unit(self.x), self.y, 20, 7)
        )
        self.assertTrue(np.all(initial >= self.problem.xl))
        self.assertTrue(np.all(initial <= self.problem.xu))
        self.assertFalse(
            np.allclose(
                initial[12:],
                official_initial_population(self.problem, self.x, self.y, 20, 8)[12:],
            )
        )

    def test_the_fill_leaves_the_callers_random_stream_alone(self):
        np.random.seed(314159)
        before = np.random.get_state()
        rows = upstream_lhs(3, 4, 5)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        np.random.seed(271828)
        np.testing.assert_array_equal(rows, upstream_lhs(3, 4, 5))

    def test_the_fill_of_a_repaired_problem_is_repaired(self):
        from src.opt_problem import build_problem

        problem = build_problem("mo-portfolio")
        rng = np.random.default_rng(1)
        x = rng.dirichlet(np.ones(problem.n_var), size=4)
        initial = official_initial_population(problem, x, rng.random((4, 2)), 9, 3)
        self.assertEqual(initial.shape, (9, problem.n_var))
        np.testing.assert_allclose(initial.sum(axis=1), 1.0)
        self.assertTrue(np.all(initial >= 0.0))

    def test_a_discrete_problem_is_filled_with_valid_designs(self):
        from src.discrete_benchmark import NAS_PROBLEMS, project_discrete_decisions

        name = "nasbench201test"
        self.assertIn(name, NAS_PROBLEMS)
        problem = SimpleNamespace(
            name=name, n_var=6, xl=np.zeros(6), xu=np.full(6, 4.0)
        )
        x = np.array([[0, 1, 2, 3, 4, 0], [4, 3, 2, 1, 0, 4]], dtype=float)
        y = np.array([[1.0, 2.0], [2.0, 1.0]])
        initial = official_initial_population(problem, x, y, 10, 5)
        self.assertEqual(initial.shape, (10, 6))
        np.testing.assert_array_equal(initial[:2], x[nds_order(y, 10)])
        np.testing.assert_array_equal(initial, project_discrete_decisions(problem, initial))
        np.testing.assert_array_equal(
            initial, official_initial_population(problem, x, y, 10, 5)
        )

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            official_initial_population(self.problem, self.x, self.y[:3], 5, 1)
        with self.assertRaises(ValueError):
            official_initial_population(self.problem, self.x[:0], self.y[:0], 5, 1)
        with self.assertRaises(ValueError):
            official_initial_population(self.problem, self.x, self.y, 0, 1)


class OfficialProblemTests(unittest.TestCase):
    def test_every_continuous_problem_is_the_upstream_class(self):
        from src.opt_problem import build_problem
        from src.problem_specs import PROBLEM_SPECS, get_nadir_point

        for name, spec in PROBLEM_SPECS.items():
            if spec.family == "discrete" or name == "molecule":
                continue
            with self.subTest(problem=name):
                problem = build_problem(name)
                self.assertTrue(type(problem).__module__.startswith("off_moo_bench."))
                self.assertEqual((problem.n_var, problem.n_obj), (spec.n_var, spec.n_obj))
                np.testing.assert_allclose(
                    np.asarray(problem.get_nadir_point(), dtype=float),
                    get_nadir_point(name),
                )

    def test_a_requested_size_reaches_the_upstream_class(self):
        from src.opt_problem import build_problem

        problem = build_problem("zdt1", n_var=5)
        self.assertEqual((problem.n_var, problem.n_obj), (5, 2))
        problem = build_problem("dtlz2", n_var=6, n_obj=2)
        self.assertEqual((problem.n_var, problem.n_obj), (6, 2))
        with self.assertRaises(ValueError):
            build_problem("bitsp20", n_var=5)


if __name__ == "__main__":
    unittest.main()
