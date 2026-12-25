"""Single-view EBU objective, protocol, and end-to-end regression tests."""

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.core.population import Population
from pymoo.indicators.hv import HV
from pymoo.optimize import minimize

from experiments.method_registry import EBU_ONLY_METHODS, EBU_ONLY_SORT_METHODS, METHOD_REGISTRY
from experiments.sample_size_common import current_protocol_version
from src.experiment import make_survival, run_experiment
from src.opt_problem import Benchmark_Problem, build_problem
from src.survival import (
    Survival_eb_shrinkage,
    Survival_ebu_only,
    Survival_ebu_only_sort,
    Survival_standard,
)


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
    return Survival_ebu_only(
        m=[10.0, 10.0], tau2=[1.0, 1.0], c=[c, c],
        s2max=[4.0, 4.0], signal=[True, True],
    )


class EBUOnlyTests(unittest.TestCase):
    def setUp(self):
        self.real = build_problem("zdt1", n_var=5)
        self.models = tuple(_Model(self.real, j) for j in range(2))
        self.X = np.random.default_rng(7).uniform(size=(12, 5))

    def problem(self, survival, kind="GPR_uncertainty"):
        return Benchmark_Problem(
            models=self.models, problem_name="zdt1", n_var=5, n_obj=2,
            xl=self.real.xl, xu=self.real.xu, use_surrogate=kind,
            objective_transform=survival.objective_transform,
        )

    def test_all_four_registered_surrogates_transform_objectives(self):
        def qr_predict(model, X):
            mean, std = model.predict(X)
            return pd.DataFrame({
                "y_q0.5": mean, "y_q0.8": mean + std,
                "y_q0.9": mean + 1.2815515655446004 * std,
                "y_q0.95": mean + 1.6 * std,
            })

        for name in EBU_ONLY_METHODS:
            family = METHOD_REGISTRY[name].family
            kind = (
                "QR_uncertainty" if family == "qr" else
                "BNN_uncertainty" if family == "bnn" else "GPR_uncertainty"
            )
            with self.subTest(family=family), patch(
                "src.opt_problem.autogluon_qr_predict", side_effect=qr_predict
            ):
                survival = _survival()
                out = self.problem(survival, kind).evaluate(
                    self.X, return_values_of=["F", "F_sur", "std"],
                    return_as_dictionary=True,
                )
                raw = self.real.evaluate(self.X) + 1.0
                np.testing.assert_allclose(out["F_sur"], raw)
                np.testing.assert_allclose(out["F"], survival.adjusted(raw, out["std"]))
                self.assertEqual(out["F"].shape, (12, 2))
                self.assertFalse(np.allclose(out["F"], raw))

    def test_single_view_ranking_reverses_raw_dominance_without_concatenation(self):
        survival = _survival(c=9.0)
        raw = np.array([[0.0, 0.0], [1.0, 1.0]])
        std = np.array([[1.0, 1.0], [0.0, 0.0]])
        adjusted = survival.adjusted(raw, std)
        pop = Population.new("F", adjusted, "std", std, "F_sur", raw, "X", self.X[:2])
        selected = survival._do(self.real, pop, n_survive=2)
        np.testing.assert_array_equal(selected.get("F"), adjusted[[1, 0]])
        np.testing.assert_array_equal(pop.get("rank"), [1, 0])
        dual = Population.new("F", raw, "std", std)
        Survival_eb_shrinkage(
            m=survival.m, tau2=survival.tau2, c=survival.c,
            s2max=survival.s2max, signal=survival.signal,
        )._do(self.real, dual, n_survive=2)
        np.testing.assert_array_equal(dual.get("rank"), [0, 0])

    def test_optimizer_population_uses_adjusted_F_and_keeps_raw_predictions(self):
        survival = _survival()
        result = minimize(
            self.problem(survival), NSGA2(pop_size=12, survival=survival),
            termination=("n_gen", 3), seed=11, verbose=False,
        )
        raw = self.real.evaluate(result.pop.get("X")) + 1.0
        np.testing.assert_allclose(result.pop.get("F_sur"), raw)
        np.testing.assert_allclose(
            result.pop.get("F"), survival.adjusted(raw, result.pop.get("std")),
        )
        self.assertEqual(result.algorithm.evaluator.n_eval, 36)

    def test_zero_c_matches_normal_trajectory(self):
        survival = _survival(c=0.0)
        single = minimize(
            self.problem(survival), NSGA2(pop_size=12, survival=survival),
            termination=("n_gen", 3), seed=11, verbose=False,
        )
        raw_problem = self.problem(survival)
        raw_problem.objective_transform = None
        normal = minimize(
            raw_problem, NSGA2(pop_size=12, survival=Survival_standard()),
            termination=("n_gen", 3), seed=11, verbose=False,
        )
        np.testing.assert_allclose(single.pop.get("X"), normal.pop.get("X"))

    def test_uninformative_objective_uses_sigma(self):
        survival = _survival()
        survival.signal[:] = False
        out = self.problem(survival).evaluate(
            self.X, return_values_of=["F", "std"], return_as_dictionary=True,
        )
        np.testing.assert_allclose(out["F"], out["std"])

    def test_make_survival_from_shared_params(self):
        source = _survival()
        params = {key: getattr(source, key) for key in ("m", "tau2", "c", "s2max", "signal")}
        params["slope"] = np.ones(2)
        single = make_survival(
            "ebu_only", lambda *_: None, self.X, self.real.evaluate(self.X),
            eb_params=params,
        )
        self.assertIsInstance(single, Survival_ebu_only)
        np.testing.assert_allclose(single.c, source.c)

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
        self.assertFalse(hasattr(survival, "objective_transform"))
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

    def test_protocol_suffix_is_new_method_only(self):
        for name in EBU_ONLY_METHODS:
            dual_name = name.replace("EBU-only", "EBU-DR")
            single = current_protocol_version("official_pool", name)
            dual = current_protocol_version("official_pool", dual_name)
            self.assertNotIn("ebu_only", dual)
            self.assertEqual(single.replace("+ebu_only_single_view_v1", ""), dual)
        for name in EBU_ONLY_SORT_METHODS:
            dual_name = name.replace("EBU-only-ori-sorting", "EBU-DR")
            sorting_only = current_protocol_version("official_pool", name)
            dual = current_protocol_version("official_pool", dual_name)
            self.assertEqual(sorting_only.replace("+ebu_only_sort_v1", ""), dual)

    def test_runner_records_raw_surrogate_mse_with_same_budget(self):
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
