"""EBU-only-ori-sorting: adjusted objectives for sorting, raw ones elsewhere."""

import contextlib
import io
import unittest

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.core.population import Population
from pymoo.indicators.hv import HV

from experiments.method_registry import EBU_ONLY_SORT_METHODS, METHOD_REGISTRY
from experiments.sample_size_common import PRIMARY_CATEGORIES, current_protocol_version
from src import survival as survival_module
from src.experiment import make_survival, run_experiment
from src.opt_problem import build_problem
from src.survival import Survival_ebu_only_sort


class _Model:
    def __init__(self, problem, objective):
        self.problem = problem
        self.objective = objective

    def predict(self, X):
        mean = self.problem.evaluate(X)[:, self.objective] + 1.0
        return mean, 0.2 + X[:, 0]

    def predict_distribution(self, X):
        mean, std = self.predict(X)
        return mean, std, mean + std, mean + 1.3 * std, mean + 1.6 * std


def _survival(c=2.0):
    return Survival_ebu_only_sort(
        m=[10.0, 10.0], tau2=[1.0, 1.0], c=[c, c],
        s2max=[4.0, 4.0], signal=[True, True],
    )


class EBUOnlySortTests(unittest.TestCase):
    def setUp(self):
        self.real = build_problem("zdt1", n_var=5)
        self.models = tuple(_Model(self.real, j) for j in range(2))
        self.X = np.random.default_rng(7).uniform(size=(12, 5))

    def test_sorting_only_changes_rank_and_keeps_raw_mating_dominance(self):
        raw = np.array([[0.0, 0.0], [1.0, 1.0]])
        std = np.array([[1.0, 1.0], [0.0, 0.0]])
        source = _survival(c=9.0)
        params = {key: getattr(source, key) for key in ("m", "tau2", "c", "s2max", "signal")}
        params["slope"] = np.ones(2)
        survival = make_survival(
            "ebu_only_sort", lambda *_: None, self.X, self.real.evaluate(self.X),
            eb_params=params,
        )
        self.assertIsInstance(survival, Survival_ebu_only_sort)
        pop = Population.new("F", raw, "std", std)
        survival._do(self.real, pop, n_survive=2)
        np.testing.assert_array_equal(pop.get("rank"), [1, 0])
        np.testing.assert_array_equal(pop.get("F"), raw)
        winner = binary_tournament(pop, np.array([[0, 1]]), NSGA2(survival=survival))
        np.testing.assert_array_equal(winner, [[0]])

    def test_sorting_only_crowding_is_computed_in_raw_space(self):
        survival = Survival_ebu_only_sort(
            m=[0.0, 0.0], tau2=[1.0, 1.0], c=[1.0, 1.0],
            s2max=[9.0, 9.0], signal=[False, False],
        )
        raw = np.array([[0., 0.], [1., 1.], [2., 2.], [3., 3.]])
        std = np.array([[3., 0.], [0., 3.], [1., 2.], [2., 1.]])
        pop = Population.new("F", raw, "std", std)
        survival._do(self.real, pop, n_survive=4)
        np.testing.assert_array_equal(pop.get("rank"), [0, 0, 0, 0])
        np.testing.assert_allclose(pop.get("crowding"), [np.inf, 2 / 3, 2 / 3, np.inf])

    def test_protocol_suffix_is_the_only_difference_from_ebu_dr(self):
        for name in EBU_ONLY_SORT_METHODS:
            dual_name = name.replace("EBU-only-ori-sorting", "EBU-DR")
            sorting_only = current_protocol_version("official_pool", name)
            dual = current_protocol_version("official_pool", dual_name)
            self.assertNotIn("ebu_only", dual)
            self.assertEqual(sorting_only.replace("+ebu_only_sort_v1", ""), dual)

    def test_the_single_view_method_is_removed(self):
        # EBU-only, which searched the adjusted objectives alone, was removed
        # on the user's decision.
        self.assertNotIn("ebu_only", PRIMARY_CATEGORIES)
        self.assertFalse(
            [spec.name for spec in METHOD_REGISTRY.values() if spec.category == "ebu_only"]
        )
        self.assertFalse(hasattr(survival_module, "Survival_ebu_only"))
        with self.assertRaises(ValueError):
            make_survival("ebu_only", lambda *_: None, self.X, self.real.evaluate(self.X))

    def test_runner_records_the_surrogate_error_with_the_same_budget(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            result = run_experiment(
                problem=self.real, problem_name="zdt1", n_gen=3, pop_size=12,
                use_surrogate="GPR_uncertainty", model_f1=self.models[0],
                model_f2=self.models[1], models=self.models, survival_function=_survival(),
                obj_min=np.zeros(2), obj_max=np.array([2.0, 12.0]),
                hv=HV(ref_point=np.array([1.1, 1.1])), use_callback=False,
                seeds=[1], print_normalization_info=False, plot_seed_objectives=False,
                final_output_size=12, return_candidate_arrays=True, report_test_mse=False,
            )
        detail = result["run_details"][0]
        self.assertNotIn("mse_test", detail)
        self.assertNotIn("MSE_test:", output.getvalue())
        self.assertAlmostEqual(detail["mse_sur_real"], 1.0)
        self.assertEqual(detail["surrogate_evaluation_count"], 36)
        self.assertEqual(detail["submitted_solution_count"], 12)
        self.assertTrue(np.isfinite(detail["hv_real"]))
        arrays = detail["candidate_arrays"]
        np.testing.assert_allclose(arrays["F_real"], self.real.evaluate(arrays["X"]))
        self.assertAlmostEqual(float(np.mean((arrays["F_real"] - arrays["F_surrogate"]) ** 2)), 1.0)


if __name__ == "__main__":
    unittest.main()
