"""Recording of the classical baselines: generations and final solutions."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.baseline import batch_experiments as batch


class _Evolver:
    """The parts of a DESDEO evolver that the recorder reads."""

    def __init__(self, population_size=3):
        self._current_gen_count = 0
        self.population = SimpleNamespace(
            individuals=np.zeros((population_size, 2)),
            objectives=np.zeros((population_size, 2)),
        )
        self.calls = 0

    def _next_gen(self):
        self.calls += 1
        self._current_gen_count += 1
        self.population.individuals += 1.0
        self.population.objectives -= 1.0

    def iterate(self, generations):
        for _ in range(generations):
            self._next_gen()


class DesdeoGenerationTests(unittest.TestCase):
    def test_populations_of_the_selected_generations_are_copied(self):
        evolver = _Evolver()
        snapshots = batch._record_desdeo_generations(evolver, (1, 3, 5))
        # Generation 1 is the initial population.
        self.assertEqual(list(snapshots), [1])
        evolver.iterate(4)
        self.assertEqual(evolver.calls, 4)
        self.assertEqual(sorted(snapshots), [1, 3, 5])
        for generation, snapshot in snapshots.items():
            np.testing.assert_array_equal(snapshot["X"], np.full((3, 2), generation - 1.0))
            np.testing.assert_array_equal(snapshot["F"], np.full((3, 2), 1.0 - generation))
        # Copies: the evolver goes on changing its own arrays.
        evolver.iterate(1)
        np.testing.assert_array_equal(snapshots[5]["X"], np.full((3, 2), 4.0))

    def test_nothing_is_installed_without_generations(self):
        evolver = _Evolver()
        method = evolver._next_gen
        self.assertEqual(batch._record_desdeo_generations(evolver, None), {})
        self.assertEqual(evolver._next_gen, method)

    def test_history_reuses_the_final_result_and_reports_its_time(self):
        def scored(value, count=4):
            return {
                "mse_sur_real": value, "hv_real": value + 1,
                "hv_percentiles": {"HVreal_75th": value + 2, "HVreal_50th": value + 3},
                "solution_count": count,
            }

        calls = []

        def score(snapshot):
            calls.append(snapshot["id"])
            if snapshot["id"] == 10:
                return {"no_feasible_solution": True, "no_feasible_reason": "empty"}
            return scored(float(snapshot["id"]))

        snapshots = {generation: {"id": generation} for generation in (1, 10, 20)}
        result = scored(0.5, count=3)
        batch._add_generation_history(result, snapshots, score, 20)
        history = result["generation_metrics"]
        self.assertEqual(history["generation"], [1, 10, 20])
        self.assertEqual(history["MSEsur_real"], [1.0, None, 0.5])
        self.assertEqual(history["HVreal"], [2.0, None, 1.5])
        self.assertEqual(history["HVreal_75th"], [3.0, None, 2.5])
        self.assertEqual(history["HVreal_50th"], [4.0, None, 3.5])
        self.assertEqual(history["solution_count"], [4, None, 3])
        self.assertEqual(calls, [1, 10])
        self.assertGreaterEqual(result["history_time"], 0.0)

        untouched = scored(1.0)
        batch._add_generation_history(untouched, {}, score, 20)
        self.assertNotIn("generation_metrics", untouched)
        self.assertNotIn("history_time", untouched)


class CandidateArchiveTests(unittest.TestCase):
    def test_final_solutions_are_returned_on_continuous_problems(self):
        from src.metrics import candidate_metric_context
        from src.opt_problem import build_problem

        problem = build_problem("zdt1")
        rng = np.random.default_rng(0)
        designs = rng.random((8, problem.n_var))
        real = np.asarray(problem.evaluate(designs, return_values_of=["F"]), dtype=float)
        hv, obj_min, obj_max = candidate_metric_context("zdt1", problem, real)
        result = batch._evaluate_solution(
            problem, designs, real + 0.1, hv, obj_min, obj_max, final_output_size=8
        )
        arrays = result["candidate_arrays"]
        np.testing.assert_allclose(arrays["X"], designs)
        np.testing.assert_allclose(arrays["F_real"], real)
        np.testing.assert_allclose(arrays["F_surrogate"], real + 0.1)
        self.assertEqual(
            batch._history_values(result),
            {
                "MSEsur_real": result["mse_sur_real"],
                "HVreal": result["hv_real"],
                **result["hv_percentiles"],
                "solution_count": 8,
            },
        )
        with self.assertRaises(ValueError):
            batch._history_values({"no_feasible_solution": True})


if __name__ == "__main__":
    unittest.main()
