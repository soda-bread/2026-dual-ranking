"""Dependency-light checks for configuration, normalization, and resume keys."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.DL_MOBO_baseline.core import (
    BoundsScaler,
    PROTOCOL_VERSION,
    Standardizer,
    _optimize_mobo_batches,
    append_row,
    current_protocol_version,
    load_config,
    read_success_keys,
    result_key,
    upstream_nds_initial_population,
)


class DiscreteMoboTests(unittest.TestCase):
    def test_order_kernel_matches_off_moo_order_features(self):
        import torch

        from experiments.DL_MOBO_baseline.discrete_mobo import OrderKernel

        x = torch.tensor([[0, 1, 2], [1, 0, 2]], dtype=torch.double)
        kernel = OrderKernel(3).double()
        similarities = kernel(x, x).to_dense().detach().numpy()
        off_diagonal = np.exp(-kernel.lengthscale.item() * 4 / 3)
        np.testing.assert_allclose(similarities, [[1, off_diagonal], [off_diagonal, 1]])

    def test_categorical_kernel_compares_integer_codes_with_batch_dimensions(self):
        import torch

        from experiments.DL_MOBO_baseline.discrete_mobo import TransformedCategoricalKernel

        kernel = TransformedCategoricalKernel().double()
        left = torch.tensor([[0, 1], [0, 7]], dtype=torch.double)
        right = torch.tensor([[0, 9], [1, 1]], dtype=torch.double).unsqueeze(0)
        actual = kernel(left, right).to_dense().detach().numpy()
        length = kernel.lengthscale.item()
        np.testing.assert_allclose(
            actual, [[[np.exp(-length / 2), np.exp(-length / 2)],
                      [np.exp(-length / 2), np.exp(-length)]]],
        )

    def test_only_changed_discrete_dl_protocols_advance(self):
        self.assertTrue(current_protocol_version("MOBO-Vallina", "bikp50").endswith("discrete_benchmark_v3"))
        self.assertTrue(current_protocol_version("End2End-Vallina", "Regex").endswith("discrete_benchmark_v3"))
        self.assertTrue(current_protocol_version("End2End-Vallina", "bitsp20").endswith("discrete_benchmark_v2"))
        self.assertTrue(current_protocol_version("End2End-Vallina", "bicvrp100").endswith("discrete_benchmark_v2"))
        self.assertTrue(current_protocol_version("End2End-Vallina", "c10mop1").endswith("discrete_benchmark_v3"))
        self.assertEqual(current_protocol_version("MOBO-Vallina", "zdt1"), PROTOCOL_VERSION)


class SharedEvaluationTests(unittest.TestCase):
    def test_final_evaluator_scores_aligned_rows_and_supports_true_only(self):
        from src.metrics import candidate_metric_context, evaluate_final_candidates, score_objectives

        problem = SimpleNamespace(n_var=1, n_obj=2)
        candidates = np.array([[.1], [.2], [.3], [.4]])
        truth = np.array([[.1, .9], [.2, .8], [.3, .7], [.4, np.inf]])
        prediction = np.array([[.2, .8], [.3, np.nan], [.4, .6], [.5, .5]])
        # The VLMOP1 nadir point is (4, 4), so these bounds put it at one.
        metrics = candidate_metric_context("vlmop1", problem, np.array([[0., 0.], [4., 4.]]))
        hv, lower, upper = metrics
        with (
            patch("src.offline_moo_adapter.evaluate_offline_moo_objectives_and_feasibility",
                  return_value=(truth, np.array([True, True, False, True]))),
            patch.object(hv, "do", wraps=hv.do) as compute_hv,
        ):
            paired = evaluate_final_candidates(problem, candidates, metrics, surrogate_y=prediction)
            # The whole set, then what is left after its best 25% and 50% are removed.
            self.assertEqual(compute_hv.call_count, 3)
            true_only = evaluate_final_candidates(problem, candidates, metrics)

        self.assertNotIn("HVsur", paired)
        self.assertFalse([name for name in paired if "IGD" in name])
        np.testing.assert_allclose(paired["normalized_ref"], [2.2, 2.2])
        np.testing.assert_array_equal(paired["candidates"], candidates[:1])
        np.testing.assert_array_equal(paired["real_y"], truth[:1])
        np.testing.assert_array_equal(paired["surrogate_y"], prediction[:1])
        self.assertEqual(paired["HVreal"], score_objectives(truth[:1], hv, lower, upper))
        self.assertAlmostEqual(paired["HVreal"], (2.2 - .1 / 4) * (2.2 - .9 / 4))
        # One surviving row: a quarter or a half of it rounds down to nothing removed.
        self.assertEqual((paired["HVreal_75th"], paired["HVreal_50th"]), (paired["HVreal"],) * 2)
        self.assertEqual(true_only["HVreal_75th"], true_only["HVreal"])
        self.assertLess(true_only["HVreal_50th"], true_only["HVreal"])
        self.assertAlmostEqual(paired["MSEsur_real"], .01)
        np.testing.assert_array_equal(true_only["candidates"], candidates[:2])
        self.assertIsNone(true_only["surrogate_y"])
        self.assertTrue(np.isfinite(true_only["HVreal"]))

    def test_baseline_loaders_reuse_the_configured_re22_task(self):
        from experiments.DL_MOBO_baseline import core
        from experiments.generative_baseline import common

        task = SimpleNamespace(problem=SimpleNamespace(xl=np.array([0.2, 1e-6, 0.])))
        pools = {"X_pool": np.ones((4, 3)), "Y_pool": np.ones((4, 2)),
                 "X_test": np.ones((2, 3)), "Y_test": np.ones((2, 2))}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.official_pool.load_official_pool", return_value=(task, pools)),
        ):
            for loader in (core.load_data, common.load_data):
                with self.subTest(loader=loader.__module__):
                    loaded, data = loader("re22", 2, 1, (2,), Path(directory))
                    self.assertIs(loaded, task)
                    self.assertEqual(loaded.problem.xl[1], 1e-6)
                    self.assertEqual(len(data["offline_indices"]), 2)
        self.assertTrue(core.current_protocol_version("MOBO-Vallina", "re22").endswith("_v2"))
        self.assertTrue(common.current_protocol_version("re22").endswith("_v2"))

    def test_all_test_mse_paths_require_complete_finite_predictions(self):
        from experiments.DL_MOBO_baseline.core import test_mse
        from experiments.baseline.batch_experiments import _compute_offline_test_mse
        from experiments.generative_baseline.core import _proxy_mse
        from src.experiment import compute_surrogate_test_mse

        x, y = np.zeros((2, 3)), np.zeros((2, 2))
        problem = SimpleNamespace(n_var=3, n_obj=2, xl=np.zeros(3), xu=np.ones(3))
        for prediction in (np.array([[1., 2.], [2., 3.]]), np.array([[1., np.nan], [2., 3.]])):
            predictor = SimpleNamespace(predict=lambda _: prediction)
            data = {"X_test": x, "y_test": y}
            with (
                patch("src.experiment.Benchmark_Problem", return_value=SimpleNamespace(evaluate=lambda *a, **k: prediction)),
                patch("experiments.baseline.batch_experiments.generate_offline_test_dataset", return_value=(x, y)),
            ):
                for calculate in (
                    lambda: compute_surrogate_test_mse(problem, "re22", None, None, None, x, y),
                    lambda: _compute_offline_test_mse(problem, {}, predictor.predict),
                    lambda: test_mse(predictor, data),
                    lambda: _proxy_mse("ParetoFlow", SimpleNamespace(proxy=predictor), data),
                ):
                    if np.isfinite(prediction).all():
                        self.assertEqual(calculate(), 4.5)
                    else:
                        with self.assertRaisesRegex(ValueError, "NaN"):
                            calculate()


class StandardizerTests(unittest.TestCase):
    def test_round_trip_and_constant_column(self):
        values = np.asarray([[1.0, 4.0], [3.0, 4.0], [5.0, 4.0]])
        scaler = Standardizer.fit(values)
        transformed = scaler.transform(values)
        np.testing.assert_allclose(scaler.inverse(transformed), values)
        np.testing.assert_allclose(transformed[:, 1], 0.0)

    def test_bounds_scaler_round_trip(self):
        scaler = BoundsScaler.fit(np.array([-2.0, 10.0]), np.array([2.0, 20.0]))
        values = np.array([[-2.0, 10.0], [0.0, 15.0], [2.0, 20.0]])
        normalized = scaler.transform(values)
        np.testing.assert_allclose(normalized, [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
        np.testing.assert_allclose(scaler.inverse(normalized), values)


class UpstreamCompatibilityTests(unittest.TestCase):
    def test_default_budget_matches_shared_comparison_protocol(self):
        config = load_config(Path(__file__).with_name("config.yaml"))
        self.assertEqual(PROTOCOL_VERSION, "off_moo_dl_baselines_official_pool_v3")
        self.assertEqual(config["optimizer"], {"n_gen": 100, "pop_size": 100})
        self.assertEqual(config["mobo"]["train_gp_data_size"], 256)
        self.assertEqual(config["mobo"]["acquisition_batch_size"], 10)
        self.assertEqual(config["mobo"]["mc_samples"], 32)
        self.assertEqual(config["mobo"]["raw_samples"], 64)
        self.assertEqual(config["mobo"]["num_restarts"], 4)
        self.assertEqual(config["mobo"]["maxiter"], 75)

    def test_mobo_portfolio_is_built_in_pending_aware_joint_chunks(self):
        import torch

        class FakeAcquisition:
            def __init__(self):
                self.pending_sizes = []

            def set_X_pending(self, values):
                self.pending_sizes.append(len(values))

        calls = []

        def fake_optimize_acqf(**kwargs):
            calls.append(kwargs)
            value = float(len(calls))
            batch = torch.full((kwargs["q"], 2), value, dtype=torch.double)
            return batch, torch.tensor(value)

        acquisition = FakeAcquisition()
        config = {
            "acquisition_batch_size": 10,
            "sequential": False,
            "num_restarts": 4,
            "raw_samples": 64,
            "batch_limit": 4,
            "maxiter": 75,
        }
        candidates = _optimize_mobo_batches(
            acquisition,
            torch.stack((torch.zeros(2), torch.ones(2))),
            output_size=23,
            config=config,
            optimize_acqf=fake_optimize_acqf,
        )

        self.assertEqual(candidates.shape, (23, 2))
        self.assertEqual([call["q"] for call in calls], [10, 10, 3])
        self.assertEqual(acquisition.pending_sizes, [10, 20])
        self.assertTrue(all(call["sequential"] is False for call in calls))
        self.assertTrue(all(call["num_restarts"] == 4 for call in calls))

    def test_nds_initialization_and_small_data_fill(self):
        from pymoo.core.problem import Problem

        problem = Problem(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))
        x = np.array([[0.9, 0.9], [0.1, 0.9], [0.9, 0.1]])
        y = x.copy()
        initial = upstream_nds_initial_population(x, y, 5, 7, problem)
        self.assertEqual(initial.shape, (5, 2))
        np.testing.assert_allclose(initial[:2], x[[1, 2]])
        np.testing.assert_allclose(initial[2], x[0])
        self.assertTrue(np.all((initial[3:] >= 0.0) & (initial[3:] <= 1.0)))

    def test_lhs_fill_is_a_function_of_opt_seed_only(self):
        from pymoo.core.problem import Problem

        problem = Problem(n_var=3, n_obj=2, xl=np.zeros(3), xu=np.ones(3))
        x = np.array([[0.2, 0.8, 0.5], [0.8, 0.2, 0.5]])
        y = x[:, :2].copy()

        np.random.seed(314159)
        caller_state = np.random.get_state()
        first = upstream_nds_initial_population(x, y, 8, 17, problem)
        restored_state = np.random.get_state()
        self.assertEqual(caller_state[0], restored_state[0])
        np.testing.assert_array_equal(caller_state[1], restored_state[1])
        self.assertEqual(caller_state[2:], restored_state[2:])

        np.random.seed(271828)
        repeated = upstream_nds_initial_population(x, y, 8, 17, problem)
        different = upstream_nds_initial_population(x, y, 8, 18, problem)
        np.testing.assert_allclose(first, repeated)
        self.assertFalse(np.allclose(first, different))


class ResumeTests(unittest.TestCase):
    def test_successful_row_round_trip(self):
        row = {
            "protocol_version": PROTOCOL_VERSION,
            "configuration_hash": "abc123",
            "problem": "zdt1",
            "method": "End2End-Vallina",
            "training_size": 50,
            "offline_seed": 1,
            "opt_seed": 2,
            "configured_n_gen": 3,
            "configured_pop_size": 10,
            # Bounds that put the ZDT1 nadir point at one.
            "objective_min": "[0.0, 0.0]",
            "objective_max": "[1.0, 7.8250663]",
            "hv_reference_point_normalized": "[2.2, 2.2]",
            "status": "success",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            previous = dict(row, opt_seed=1, HVreal=0.4, HVsur=0.5, IGDplus=0.2, IGDplus_sur=0.3)
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, list(previous))
                writer.writeheader()
                writer.writerow(previous)
            append_row(path, row)
            self.assertEqual(read_success_keys(path), {result_key(previous), result_key(row)})
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                # Columns of indicators that are no longer reported are dropped.
                self.assertFalse(
                    [name for name in reader.fieldnames if name == "HVsur" or "IGD" in name]
                )
                previous_record = next(reader)
                self.assertEqual(previous_record["HVreal"], "0.4")


if __name__ == "__main__":
    unittest.main()
