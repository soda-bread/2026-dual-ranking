"""Reference vectors, generations, adaptation and time penalty of the DESDEO baselines."""

from __future__ import annotations

import contextlib
import importlib
import io
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.baseline import batch_experiments as batch
from src.opt_problem import build_problem


class ReferenceVectorTests(unittest.TestCase):
    def test_lattice_has_100_vectors_for_two_objectives(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module("desdeo_emo.othertools.ReferenceVectors")
        # Two objectives: the population of the other methods.  Three and
        # more: the lattice of the official class.
        for n_obj, resolution, count in ((2, 99, 100), (3, 13, 105), (4, 7, 120)):
            self.assertEqual(batch._lattice_resolution(n_obj), resolution)
            self.assertEqual(batch._reference_vector_count(n_obj), count)
            vectors = module.ReferenceVectors(resolution, n_obj)
            self.assertEqual(vectors.number_of_vectors, count)
        self.assertEqual(batch.OFFICIAL_LATTICE_RESOLUTIONS[1:3], (13, 7))


class RveaRunTests(unittest.TestCase):
    """Prob-RVEA and TGPR-MO through their runners, for five generations."""

    def _run(self, runner):
        problem = build_problem(problem_name="zdt1")
        x = np.random.default_rng(1).random((120, problem.n_var))
        y = problem.evaluate(x, return_values_of=["F"])
        log = SimpleNamespace(evolver=None, factors=[], generations=[], picked=[], live=[])

        def record(evolver, count):
            self.assertEqual(count, 100)
            self.assertEqual(evolver.reference_vectors.number_of_vectors, 100)
            self.assertEqual(len(evolver.population.individuals), 100)
            log.evolver = evolver
            operator = evolver.selection_operator
            factor, select, keep = (
                operator._partial_penalty_factor, operator.do, evolver.population.keep,
            )

            def recorded_factor():
                log.generations.append(evolver._current_gen_count)
                log.factors.append(factor())
                return log.factors[-1]

            def recorded_select(population, vectors):
                chosen = select(population, vectors)
                log.picked.append(len(np.unique(chosen)))
                return chosen

            def recorded_keep(indices):
                keep(indices)
                log.live.append(len(evolver.population.individuals))

            operator._partial_penalty_factor = recorded_factor
            operator.do = recorded_select
            evolver.population.keep = recorded_keep

        config = {
            "dataset_source": "official_pool", "train_seed": 1,
            "n_gen": 5, "pop_size": 100, "history_generations": (1, 3, 5),
        }
        with (
            patch.object(batch, "generate_offline_dataset", lambda *a, **k: (x, y)),
            patch.object(batch, "generate_offline_test_dataset", lambda *a, **k: (x, y)),
            patch.object(
                batch, "initial_population_from_offline_dataset",
                lambda x_data, population_size, seed: x_data[:population_size],
            ),
            patch.object(batch, "_require_reference_vectors", record),
            # Several iterations, as a full run has.
            patch.object(batch, "OFFICIAL_ADAPTATION_INTERVAL", 2),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result, = runner("zdt1", problem, config, [1])
        self.assertNotIn("error_message", result)
        return log, result

    def _check(self, log, result):
        # Five generations: the initial population and four of offspring.
        self.assertEqual(log.generations, [0, 1, 2, 3])
        self.assertEqual(result["optimizer_generation_count"], 5)
        self.assertEqual(result["generation_metrics"]["generation"], [1, 3, 5])
        # The next generation holds what the vectors picked and nothing else.
        self.assertEqual(log.live, log.picked)
        self.assertLess(min(log.live), 100)
        self.assertEqual(result["submitted_solution_count"], log.live[-1])
        self.assertEqual(result["generation_metrics"]["solution_count"][-1], log.live[-1])
        # The adaptation is the one of the official class, without a guard.
        self.assertNotIn("adapt", vars(log.evolver.reference_vectors))

    def test_prob_rvea(self):
        log, result = self._run(batch._run_prob_rvea_problem)
        self._check(log, result)
        # The time ratio is the share of the offspring generations completed.
        np.testing.assert_allclose(log.factors, 2 * np.square(np.arange(4) / 4))
        # Iterations of two generations here, ten in a full run.
        self.assertEqual(log.evolver._iteration_counter, 2)
        vectors = log.evolver.reference_vectors
        self.assertFalse(np.allclose(vectors.values, vectors.initial_values))

    def test_tgpr_mo_caps_the_penalty_factor_at_one(self):
        log, result = self._run(batch._run_tgpr_mo_problem)
        self._check(log, result)
        np.testing.assert_allclose(log.factors, [0.0, 0.125, 0.5, 1.0])
        # One iteration, and so one adaptation, for each of the four.
        self.assertEqual(log.evolver._iteration_counter, 4)


class ScheduleTests(unittest.TestCase):
    def test_every_method_runs_n_gen_generations(self):
        self.assertEqual(batch._offspring_generations(100), 99)
        self.assertEqual(batch._offspring_generations(1), 0)
        with self.assertRaises(ValueError):
            batch._offspring_generations(0)
        rvea = batch._rvea_termination_kwargs(100)
        # No evaluation budget: the official class counts generations.
        self.assertEqual(rvea["total_function_evaluations"], 0)
        self.assertEqual(rvea["n_iterations"] * rvea["n_gen_per_iter"], 99)
        # Theta of Prob-MOEA/D reaches its maximum at the last evaluation.
        self.assertEqual(
            batch._moead_termination_kwargs(100, 100)["total_function_evaluations"], 10000
        )
        self.assertEqual(
            batch._moead_termination_kwargs(100, 105)["total_function_evaluations"], 10500
        )

    def test_adaptations_of_a_run(self):
        # Prob-RVEA and Prob-MOEA/D: before every tenth generation.
        self.assertEqual(batch._prob_iteration_lengths(99), [10] * 9 + [9])
        self.assertEqual(batch._prob_iteration_lengths(20), [10, 10])
        self.assertEqual(batch._prob_iteration_lengths(0), [])
        # TGPR-MO: ten iterations, as the 10 x 100 generations of its driver.
        self.assertEqual(batch._tgpr_iteration_lengths(1000), [100] * 10)
        self.assertEqual(batch._tgpr_iteration_lengths(99), [10] * 9 + [9])
        self.assertEqual(batch._tgpr_iteration_lengths(4), [1, 1, 1, 1])
        self.assertEqual(batch._tgpr_iteration_lengths(0), [])
        iterations = []
        evolver = SimpleNamespace(n_gen_per_iter=None)
        evolver.iterate = lambda: iterations.append(evolver.n_gen_per_iter)
        batch._run_search(evolver, [10, 10, 9])
        self.assertEqual(iterations, [10, 10, 9])

    def test_prob_moead_runs_its_generations(self):
        problem = build_problem(problem_name="zdt1")
        x = np.random.default_rng(2).random((120, problem.n_var))
        y = problem.evaluate(x, return_values_of=["F"])
        config = {
            "dataset_source": "official_pool", "train_seed": 1,
            "n_gen": 3, "pop_size": 100, "history_generations": (1, 3),
        }
        with (
            patch.object(batch, "generate_offline_dataset", lambda *a, **k: (x, y)),
            patch.object(batch, "generate_offline_test_dataset", lambda *a, **k: (x, y)),
            patch.object(
                batch, "initial_population_from_offline_dataset",
                lambda x_data, population_size, seed: x_data[:population_size],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result, = batch._run_prob_moead_problem("zdt1", problem, config, [1])
        self.assertNotIn("error_message", result)
        self.assertEqual(result["optimizer_generation_count"], 3)
        # One design per vector in every generation.
        self.assertEqual(result["surrogate_evaluation_count"], 300)
        self.assertEqual(result["submitted_solution_count"], 100)
        self.assertEqual(result["generation_metrics"]["generation"], [1, 3])


class OfficialAdaptationTests(unittest.TestCase):
    def test_both_methods_adapt_the_vectors(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        vectors_module = importlib.import_module("desdeo_emo.othertools.ReferenceVectors")
        rvea = importlib.import_module("desdeo_emo.EAs.ProbRVEA").ProbRVEA_v3
        moead = importlib.import_module("desdeo_emo.EAs.ProbMOEAD").ProbMOEAD
        fitness = np.array([[0.0, 5.0], [1.0, 900.0], [0.4, 20.0]])
        official = vectors_module.ReferenceVectors(49, 2)
        official.adapt(fitness)

        def evolver_of(cls):
            evolver = SimpleNamespace(
                reference_vectors=vectors_module.ReferenceVectors(49, 2),
                population=SimpleNamespace(fitness=fitness),
                _ref_vectors_are_focused=False,
            )
            evolver.manage_preferences = MethodType(cls.manage_preferences, evolver)
            return evolver

        with contextlib.redirect_stdout(io.StringIO()):
            published = evolver_of(rvea)
            published.manage_preferences()
            restored = evolver_of(rvea)
            batch._install_prob_rvea_adaptation(restored)
            restored.manage_preferences()
            inherited = evolver_of(moead)
            inherited.manage_preferences()
        # The published Prob-RVEA leaves its vectors where they were.
        np.testing.assert_array_equal(
            published.reference_vectors.values,
            vectors_module.ReferenceVectors(49, 2).values,
        )
        for evolver in (restored, inherited):
            np.testing.assert_allclose(evolver.reference_vectors.values, official.values)


if __name__ == "__main__":
    unittest.main()
