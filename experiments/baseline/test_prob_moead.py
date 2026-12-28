"""Reference vectors, budget and adaptation of Prob-RVEA and Prob-MOEA/D."""

from __future__ import annotations

import contextlib
import importlib
import io
import unittest
from types import SimpleNamespace

import numpy as np

from experiments.baseline import batch_experiments as batch
from src.generation_history import history_generations


class OfficialReferenceVectorTests(unittest.TestCase):
    def test_count_is_the_lattice_of_the_official_class(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module("desdeo_emo.othertools.ReferenceVectors")
        for n_obj, count in ((2, 50), (3, 105), (4, 120)):
            self.assertEqual(batch._official_reference_vector_count(n_obj), count)
            resolution = batch.OFFICIAL_LATTICE_RESOLUTIONS[n_obj - 2]
            vectors = module.ReferenceVectors(resolution, n_obj)
            self.assertEqual(vectors.number_of_vectors, count)

    def test_run_stops_as_the_official_evaluation_check(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module("desdeo_emo.EAs.BaseEA")
        for live, offspring, generations, evaluations in (
            (50, 50, 201, 10050), (105, 105, 96, 10080), (105, 106, 95, 10069),
        ):
            evolver = module.BaseEA(total_function_evaluations=10000)
            evolver._function_evaluation_count = live
            count = 1
            while evolver.check_FE_count():
                evolver._function_evaluation_count += offspring
                count += 1
            self.assertEqual(
                (count, evolver._function_evaluation_count),
                (generations, evaluations),
            )
            self.assertEqual(
                batch._official_generation_count(100, 100, live, offspring), count
            )
        # An initial population above the budget is not evolved.
        self.assertEqual(batch._official_generation_count(1, 10, 105), 1)

    def test_odd_population_has_one_more_child_in_prob_rvea(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module(
            "desdeo_emo.recombination.SimulatedBinaryCrossover"
        )
        for parents, name, expected in (
            (105, "dtlz2", 106), (50, "zdt1", 50), (105, "tritsp20", 105),
        ):
            problem = SimpleNamespace(name=name)
            count = batch._prob_rvea_offspring_count(problem, parents)
            self.assertEqual(count, expected)
            if name != "tritsp20":
                children = module.SBX_xover().do(np.random.random((parents, 4)))
                self.assertEqual(len(children), count)

    def test_history_compares_equal_evaluation_counts(self):
        shared = history_generations(100)
        two = batch._history_generation_map(shared, 100, 100, 50)
        self.assertEqual((two[1], two[10], two[50], two[100]), (1, 20, 100, 201))
        three = batch._history_generation_map(shared, 100, 100, 105)
        self.assertEqual((three[1], three[10], three[100]), (1, 9, 96))
        for generation, own in three.items():
            if 1 < generation < 100:
                self.assertLessEqual(own * 105, generation * 100)


class OfficialAdaptationTests(unittest.TestCase):
    def test_vectors_adapt_before_every_tenth_generation(self):
        iterations = []
        evolver = SimpleNamespace(n_gen_per_iter=None)
        evolver.iterate = lambda: iterations.append(evolver.n_gen_per_iter)
        batch._run_with_official_adaptation(evolver, 199)
        self.assertEqual(iterations, [10] * 19 + [9])
        iterations.clear()
        batch._run_with_official_adaptation(evolver, 0)
        self.assertEqual(iterations, [])

    @staticmethod
    def _guarded_vectors():
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module("desdeo_emo.othertools.ReferenceVectors")
        vectors, official = (module.ReferenceVectors(49, 2) for _ in range(2))
        batch._install_degenerate_range_guard(
            SimpleNamespace(reference_vectors=vectors)
        )
        return vectors, official

    def test_valid_ranges_adapt_as_the_official_class(self):
        vectors, official = self._guarded_vectors()
        fitness = np.array([[0.0, 5.0], [1.0, 900.0], [0.4, 20.0]])
        vectors.adapt(fitness)
        official.adapt(fitness)
        np.testing.assert_array_equal(vectors.values, official.values)

    def test_constant_objective_keeps_the_vectors(self):
        vectors, _ = self._guarded_vectors()
        before = vectors.values.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            vectors.adapt(np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]))
        np.testing.assert_array_equal(vectors.values, before)


if __name__ == "__main__":
    unittest.main()
