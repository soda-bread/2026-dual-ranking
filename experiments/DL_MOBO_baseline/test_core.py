"""Dependency-light checks for configuration, normalization, and resume keys."""

from __future__ import annotations

import ast
import csv
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.DL_MOBO_baseline import BASELINE_NAMES
from experiments.DL_MOBO_baseline.core import (
    BEST_ROWS_BLOCKS,
    BEST_ROWS_KEY,
    COM_ALGORITHM_KEYS,
    TRAINER_METHODS,
    VALLINA_ALGORITHM_KEYS,
    MOBO_ALGORITHM_KEYS,
    MOBO_GENERATION_KEYS,
    OFFLINE_MOO_ROOT,
    BoundsScaler,
    PROTOCOL_VERSION,
    Standardizer,
    SearchSpace,
    _run_nsga2,
    append_row,
    current_protocol_version,
    load_config,
    read_success_keys,
    result_key,
    optimize_neural,
    trainer_configs,
)


def _initial_population(x, y, size, seed, problem):
    """Capture the rows COM passes to NSGA-II without running the search."""
    predictor = SimpleNamespace(search_rows=np.arange(len(x)), encode_x=None)
    with patch("experiments.DL_MOBO_baseline.core._run_nsga2") as search:
        search.side_effect = lambda problem, initial, *args, **kwargs: (initial, 0)
        initial, _ = optimize_neural(
            predictor, SimpleNamespace(problem=problem), x, y, 1, size, seed,
            SearchSpace(lower=problem.xl, span=problem.xu - problem.xl),
        )
    return initial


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
        self.assertEqual(
            current_protocol_version("MOBO-Vallina", "zdt1"),
            f"{PROTOCOL_VERSION}+upstream_mobo_v2",
        )
        self.assertEqual(
            current_protocol_version("MultipleModels-COM", "zdt1"),
            f"{PROTOCOL_VERSION}+com_unpruned_90_10_v2",
        )
        for method in ("End2End-Vallina", "MultiHead-Vallina", "MultipleModels-Vallina"):
            self.assertEqual(
                current_protocol_version(method, "zdt1"),
                f"{PROTOCOL_VERSION}+upstream_vallina_v2",
            )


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
        # The upstream filter: a row goes when its design or its true
        # objectives are not finite.  The flag of the Molecule oracle and a
        # missing prediction remove nothing.
        np.testing.assert_array_equal(paired["candidates"], candidates[:3])
        np.testing.assert_array_equal(paired["real_y"], truth[:3])
        np.testing.assert_array_equal(paired["surrogate_y"], prediction[:3])
        self.assertEqual(paired["HVreal"], score_objectives(truth[:3], hv, lower, upper))
        self.assertAlmostEqual(
            paired["HVreal"],
            (2.2 - .1 / 4) * (2.2 - .9 / 4) + (2.2 - .2 / 4) * .1 / 4 + (2.2 - .3 / 4) * .1 / 4,
        )
        # The hypervolume is the same with and without a surrogate.
        for name in ("HVreal", "HVreal_75th", "HVreal_50th"):
            self.assertEqual(paired[name], true_only[name])
        self.assertEqual(true_only["HVreal_75th"], true_only["HVreal"])
        self.assertLess(true_only["HVreal_50th"], true_only["HVreal"])
        # The error is taken over the rows with a finite prediction.
        self.assertAlmostEqual(paired["MSEsur_real"], .01)
        np.testing.assert_array_equal(true_only["candidates"], candidates[:3])
        self.assertIsNone(true_only["surrogate_y"])
        self.assertTrue(np.isnan(true_only["MSEsur_real"]))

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

    def test_all_test_mse_paths_give_nan_for_incomplete_predictions(self):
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
                        # An invalid error: NaN, and the run goes on.
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            self.assertTrue(np.isnan(calculate()))


class GenerationMetricsTests(unittest.TestCase):
    def test_result_rows_have_the_generation_column(self):
        from experiments.DL_MOBO_baseline.core import RESULT_FIELDS
        from src.generation_history import HISTORY_COLUMN

        self.assertIn(HISTORY_COLUMN, RESULT_FIELDS)

    def test_recorded_generations_are_scored_like_the_final_population(self):
        from experiments.DL_MOBO_baseline.core import _generation_metrics
        from src.generation_history import history_from_json

        def evaluation(value, count):
            return {
                "MSEsur_real": value, "HVreal": value + 1, "HVreal_75th": value + 2,
                "HVreal_50th": value + 3, "candidates": np.zeros((count, 2)),
            }

        calls = []

        def evaluate(designs):
            calls.append(float(designs[0, 0]))
            if designs[0, 0] == 10:
                raise RuntimeError("No finite feasible candidates remained.")
            return evaluation(float(designs[0, 0]), len(designs))

        designs = {generation: np.full((4, 2), generation) for generation in (1, 10, 20, 30)}
        text = _generation_metrics(designs, evaluate, 30, evaluation(0.5, 3))
        history = history_from_json(text)
        self.assertEqual(history["generation"], [1, 10, 20, 30])
        # A generation without a scorable solution has empty values, and the
        # last one is the final evaluation, which is not computed again.
        self.assertEqual(history["MSEsur_real"], [1.0, None, 20.0, 0.5])
        self.assertEqual(history["HVreal"], [2.0, None, 21.0, 1.5])
        self.assertEqual(history["HVreal_75th"], [3.0, None, 22.0, 2.5])
        self.assertEqual(history["HVreal_50th"], [4.0, None, 23.0, 3.5])
        self.assertEqual(history["solution_count"], [4, None, 4, 3])
        self.assertEqual(calls, [1.0, 10.0, 20.0])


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
        self.assertEqual(PROTOCOL_VERSION, "off_moo_dl_baselines_official_pool_v5")
        self.assertEqual(config["optimizer"], {"n_gen": 100, "pop_size": 100})

    def test_upstream_settings_except_com_data_selection(self):
        import yaml

        config = load_config(Path(__file__).with_name("config.yaml"))
        folder = OFFLINE_MOO_ROOT / "configs" / "algorithm"
        if not folder.exists():
            self.skipTest("Off-MOO-Bench is not available.")
        trainer_blocks = {block for block, _ in TRAINER_METHODS.values()}
        self.assertEqual(
            trainer_blocks,
            {"gradnorm", "pcgrad", "com", "iom", "roma", "ict", "trimentoring"},
        )
        # The End2End and the MultiHead model of a trainer share a block, so
        # the block is compared with the upstream file of either model.
        self.assertEqual(
            [method for method, (block, _) in TRAINER_METHODS.items()
             if block in ("gradnorm", "pcgrad")],
            ["End2End-GradNorm", "End2End-PcGrad", "MultiHead-GradNorm", "MultiHead-PcGrad"],
        )
        for block, keys, name in (
            ("neural", VALLINA_ALGORITHM_KEYS, "MultiHead-Vallina.yaml"),
            *(
                (block, keys, f"{method}.yaml")
                for method, (block, keys) in TRAINER_METHODS.items()
            ),
            ("mobo", MOBO_ALGORITHM_KEYS, "MOBO-Vallina.yaml"),
        ):
            upstream = yaml.safe_load((folder / name).read_text(encoding="utf-8"))
            if block == "mobo":
                # Read by experiment.py only; MOBO does not prune its data.
                self.assertIs(upstream.pop("data_pruning"), False)
                # Upstream runs 200 generations on a discrete task.  Here
                # the search has the generations of every NSGA-II of the
                # run (the user's decision of 2026-12-28).
                for key in MOBO_GENERATION_KEYS:
                    self.assertEqual(upstream[key], 200)
                    upstream[key] = None
            elif block in trainer_blocks:
                # Upstream keeps the best 20 % of the rows for these trainers.
                self.assertEqual(
                    (upstream["data_pruning"], upstream["data_preserved_ratio"]),
                    (True, 0.2),
                )
                upstream.update(data_pruning=False, data_preserved_ratio=1.0)
            self.assertEqual(set(upstream), set(keys))
            self.assertEqual({key: config[block][key] for key in keys}, upstream)
        self.assertIn("MultiHead-Vallina", config["methods"])
        self.assertEqual(config["neural"]["hidden_size"][0], 2048)
        self.assertEqual(config["neural"]["val_ratio"], 0.9)
        # Entries that upstream fixes in experiment.py and configs/default.yaml.
        default = yaml.safe_load(
            (OFFLINE_MOO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
        )
        for block in trainer_blocks:
            self.assertEqual(config[block]["hidden_size"], [2048, 2048])
            self.assertEqual(config[block]["val_ratio"], 0.9)
            if block in BEST_ROWS_BLOCKS:
                self.assertEqual(config[block][BEST_ROWS_KEY], default[BEST_ROWS_KEY])
            else:
                self.assertNotIn(BEST_ROWS_KEY, config[block])
        self.assertEqual(BEST_ROWS_BLOCKS, ("iom", "roma", "ict", "trimentoring"))
        self.assertIs(config["iom"]["keep_upstream_update_order"], True)
        self.assertIs(config["iom"]["keep_upstream_gradient_accumulation"], True)
        # The user's decisions of 2026-12-27.  The algorithms keep upstream's
        # design: the IOM particles and the solver of each task.
        self.assertIs(config["iom"]["keep_upstream_fixed_particles"], True)
        self.assertIs(config["mobo"]["keep_upstream_logits_route"], True)
        # The user's decision of 2026-12-28: the categorical kernel divides by
        # the number of positions, a correction of the upstream code.
        self.assertIs(config["mobo"]["keep_upstream_categorical_kernel"], False)
        # Decoding, coordinate transforms and the returned designs are
        # corrected: one normalization by the problem bounds, logits decoded
        # position by position, and the repair of every method.
        self.assertIs(config["mobo"]["keep_upstream_normalization"], False)
        self.assertIs(config["mobo"]["keep_upstream_to_integers"], False)
        self.assertIs(config["mobo"]["keep_upstream_final_designs"], False)
        # The search uses the box of the problem, gives the model the
        # permutation it was trained on and reads nothing outside the N rows.
        from experiments.DL_MOBO_baseline.core import DEFAULT_SEARCH_CONFIG

        self.assertEqual(config["search"], {
            "keep_upstream_dataset_bounds": False,
            "keep_upstream_to_integers": False,
            "keep_upstream_permutation_inputs": False,
            "keep_upstream_final_designs": False,
        })
        self.assertEqual(DEFAULT_SEARCH_CONFIG, config["search"])
        # Selected by name (user's decisions); MOBO-Vallina is in the default run.
        self.assertEqual(
            set(BASELINE_NAMES) - set(config["methods"]),
            {
                "End2End-GradNorm", "End2End-PcGrad",
                "MultiHead-GradNorm", "MultiHead-PcGrad",
                "MultipleModels-ICT", "MultipleModels-TriMentoring",
            },
        )
        self.assertIn("MOBO-Vallina", config["methods"])

    def test_duplicate_elimination_keeps_the_budget_and_the_population_size(self):
        from pymoo.core.problem import Problem

        class UnitProblem(Problem):
            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = np.column_stack((x[:, 0], 1.0 - x[:, 0] + x[:, 1]))

        problem = UnitProblem(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))
        rng = np.random.default_rng(3)
        initial = rng.random((6, 2))
        initial[3:] = initial[:3]  # three duplicated rows are removed at the start

        candidates, evaluations = _run_nsga2(
            problem, initial, {}, 4, 11, eliminate_duplicates=True, fill_population=True,
        )
        self.assertEqual(candidates.shape, (6, 2))
        # The three removed rows are not evaluated in the first generation.
        self.assertEqual(evaluations, 4 * 6 - 3)
        candidates, evaluations = _run_nsga2(
            problem, initial, {}, 4, 11, eliminate_duplicates=False,
        )
        self.assertEqual((candidates.shape, evaluations), ((6, 2), 4 * 6))

    def test_nds_initialization_and_small_data_fill(self):
        from pymoo.core.problem import Problem

        problem = Problem(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))
        x = np.array([[0.9, 0.9], [0.1, 0.9], [0.9, 0.1]])
        y = x.copy()
        initial = _initial_population(x, y, 5, 7, problem)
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
        first = _initial_population(x, y, 8, 17, problem)
        restored_state = np.random.get_state()
        self.assertEqual(caller_state[0], restored_state[0])
        np.testing.assert_array_equal(caller_state[1], restored_state[1])
        self.assertEqual(caller_state[2:], restored_state[2:])

        np.random.seed(271828)
        repeated = _initial_population(x, y, 8, 17, problem)
        different = _initial_population(x, y, 8, 18, problem)
        np.testing.assert_allclose(first, repeated)
        self.assertFalse(np.allclose(first, different))


def _upstream_source(relative_path):
    path = OFFLINE_MOO_ROOT / relative_path
    if not path.exists():
        raise unittest.SkipTest("Off-MOO-Bench is not available.")
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _definition(source, name):
    """Syntax tree of one top-level class or function, without positions."""

    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            return ast.dump(node)
    raise AssertionError(f"{name} is not defined.")


def _com_data(rows=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((rows, 3))
    y = np.column_stack((x[:, 0], 1.0 - x[:, 0] + x[:, 1:].sum(axis=1)))
    return {"X_train": x, "y_train": y}


def _com_config(**changes):
    config = dict(load_config(Path(__file__).with_name("config.yaml"))["com"])
    config.update(n_epochs=3, batch_size=16, hidden_size=[8, 8])
    config.update(changes)
    return config


class OfficialMultiHeadTests(unittest.TestCase):
    def test_multihead_uses_all_heads_in_objective_order(self):
        import torch
        from experiments.DL_MOBO_baseline.core import fit_neural_predictor
        from experiments.DL_MOBO_baseline.official_neural import upstream_modules

        if not OFFLINE_MOO_ROOT.exists():
            self.skipTest("Off-MOO-Bench is not available.")
        config = load_config(Path(__file__).with_name("config.yaml"))
        neural = dict(config["neural"], hidden_size=[8, 8], n_epochs=2, batch_size=8)
        rng = np.random.default_rng(7)
        x = rng.random((40, 3))
        y = np.column_stack((x[:, 0], x[:, 1] + 10, -x[:, 2]))
        data = {"X_train": x, "y_train": y}
        predictor = fit_neural_predictor(
            "MultiHead-Vallina", data, neural, trainer_configs(config), 1,
            torch.device("cpu"),
        )
        self.assertTrue(predictor.joint)
        self.assertEqual(predictor.fit_size, 36)
        np.testing.assert_array_equal(predictor.search_rows, np.arange(len(x)))
        model, = predictor.models
        self.assertIsInstance(model, upstream_modules().multi_head_nets.MultiHeadModel)
        self.assertEqual(model.hidden_size, 8)
        self.assertEqual(predictor.forward_objs, (0, 1, 2))
        self.assertTrue(all(not head.training for head in model.obj2head.values()))
        with torch.no_grad():
            inputs = torch.as_tensor(predictor.x_scaler.transform(x[:5]), dtype=torch.float32)
            raw = model(inputs, forward_objs=[0, 1, 2]).numpy()
        expected = predictor.y_scaler.inverse(raw)
        np.testing.assert_allclose(predictor.predict(x[:5]), expected)
        np.testing.assert_allclose(predictor.predict_features(x[:5]), expected)

    def test_multihead_resume_hash_tracks_neural_settings(self):
        from experiments.DL_MOBO_baseline.core import method_configuration_hash

        blocks = tuple(dict.fromkeys(block for block, _ in TRAINER_METHODS.values()))

        def key(epochs, alpha, method="MultiHead-Vallina", changed="com"):
            trainers = {block: {"alpha": 0.1} for block in blocks}
            trainers[changed] = {"alpha": alpha}
            return method_configuration_hash(method, {"n_epochs": epochs}, trainers, {})

        self.assertNotEqual(key(1, 0.1), key(2, 0.1))
        self.assertEqual(key(1, 0.1), key(1, 0.2))
        # A trainer method follows its own block and no other one.
        for method, (block, _) in TRAINER_METHODS.items():
            with self.subTest(method=method):
                self.assertEqual(key(1, 0.1, method), key(2, 0.1, method))
                self.assertNotEqual(key(1, 0.1, method), key(1, 0.2, method, block))
                other = next(name for name in blocks if name != block)
                self.assertEqual(key(1, 0.1, method), key(1, 0.2, method, other))


class OfficialComTests(unittest.TestCase):
    def test_com_keeps_every_row_unless_pruning_is_requested(self):
        from experiments.DL_MOBO_baseline.official_neural import pruned_rows
        from src.off_moo_selection import get_N_nondominated_index

        y = _com_data(rows=55)["y_train"]
        np.testing.assert_array_equal(pruned_rows(y, _com_config()), np.arange(len(y)))
        pruned = _com_config(data_pruning=True, data_preserved_ratio=0.2, val_ratio=0.9)
        kept = pruned_rows(y, pruned)
        self.assertEqual(len(kept), 11)  # int(55 * 0.2)
        self.assertEqual(kept.tolist(), get_N_nondominated_index(y, 11))
        with self.assertRaises(ValueError):
            pruned_rows(y[:9], pruned)

    def test_fit_equals_the_upstream_training_calls(self):
        """Compare against the upstream trainer with an unpruned 90/10 split."""

        import torch

        from experiments.DL_MOBO_baseline.core import set_seed
        from experiments.DL_MOBO_baseline.official_neural import (
            fit_official_predictor,
            upstream_modules,
        )

        if not OFFLINE_MOO_ROOT.exists():
            self.skipTest("Off-MOO-Bench is not available.")
        data, config, seed = _com_data(rows=50), _com_config(), 7
        predictor = fit_official_predictor(
            "MultipleModels-COM", data, config, seed, torch.device("cpu")
        )
        np.testing.assert_array_equal(predictor.search_rows, np.arange(len(data["X_train"])))
        self.assertEqual(predictor.fit_size, 45)

        modules = upstream_modules()
        upstream_data, nets, trainer_module = modules.data, modules.multiple_nets, modules.multiple_trainer
        self.assertTrue(
            all(isinstance(m, nets.ConservativeObjectiveModel) for m in predictor.models)
        )
        # multiple_models/experiment.py::run from set_seed to trainer.launch.
        x_all, y_all = data["X_train"], data["y_train"]
        keep = predictor.search_rows
        mean, deviation = x_all.mean(axis=0), x_all.std(axis=0)
        X = (x_all[keep] - mean) / deviation
        y = (y_all[keep] - y_all.mean(axis=0)) / y_all.std(axis=0)
        settings = {key: config[key] for key in COM_ALGORITHM_KEYS}
        settings.update(use_wandb=False, save_ckpt_metric="rank_corr")
        import contextlib
        import io

        set_seed(seed)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            model = nets.MultipleModels(
                n_dim=3, n_obj=2, train_mode="com", hidden_size=[8, 8],
                save_dir=folder, save_prefix="reference",
            )
            model.set_kwargs(**upstream_data.tkwargs)
            trainer_func = trainer_module.get_trainer("com")
            for which_obj in range(2):
                y0 = y[:, which_obj].copy().reshape(-1, 1)
                settings["which_obj"] = which_obj
                settings["input_shape"] = X[0].shape
                trainer = trainer_func(
                    model=list(model.obj2model.values())[which_obj], config=settings
                )
                train, valid, test = upstream_data.get_dataloader(
                    X, y0, X[:1], y0[:1], val_ratio=0.9, batch_size=settings["batch_size"]
                )
                self.assertEqual((len(train.dataset), len(valid.dataset)), (45, 5))
                self.assertTrue(set(train.dataset.indices).isdisjoint(valid.dataset.indices))
                trainer.launch(train, valid, test, retrain_model=True)
        for ours, theirs in zip(predictor.models, model.obj2model.values()):
            for name, value in theirs.state_dict().items():
                self.assertTrue(torch.equal(ours.state_dict()[name], value), name)

        prediction = predictor.predict(x_all[:4])
        self.assertEqual(prediction.shape, (4, 2))
        self.assertTrue(np.all(np.isfinite(prediction)))

    def test_permutation_tasks_keep_raw_designs(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import fit_official_predictor

        if not OFFLINE_MOO_ROOT.exists():
            self.skipTest("Off-MOO-Bench is not available.")
        predictor = fit_official_predictor(
            "MultipleModels-COM", _com_data(), _com_config(n_epochs=1), 1,
            torch.device("cpu"), normalize_x=False
        )
        np.testing.assert_array_equal(predictor.x_scaler.mean, np.zeros(3))
        np.testing.assert_array_equal(predictor.x_scaler.scale, np.ones(3))
        # Objectives are standardized on every task.
        self.assertFalse(np.allclose(predictor.y_scaler.scale, 1.0))


def _trainer_config(block, **changes):
    config = dict(load_config(Path(__file__).with_name("config.yaml"))[block])
    config.update(n_epochs=2, batch_size=16, hidden_size=[8, 8])
    config.update(changes)
    return config


def _joint_weights(model):
    """Tensors of an End2End or MultiHead model; the heads are in a plain dict."""

    parts = [model, *getattr(model, "obj2head", {}).values()]
    return [value for part in parts for value in part.state_dict().values()]


def _reference_joint_model(method, data, config, seed):
    """end2end/ and multi_head/experiment.py::run from set_seed to trainer.launch."""

    import contextlib
    import io
    import os
    import warnings

    from experiments.DL_MOBO_baseline import core
    from experiments.DL_MOBO_baseline.official_neural import upstream_modules

    modules = upstream_modules()
    tkwargs = modules.data.tkwargs
    x_all, y_all = data["X_train"], data["y_train"]
    X = (x_all - x_all.mean(axis=0)) / x_all.std(axis=0)
    y = (y_all - y_all.mean(axis=0)) / y_all.std(axis=0)
    model_name, train_mode = method.split("-")
    keys = (
        TRAINER_METHODS[method][1] if method in TRAINER_METHODS else VALLINA_ALGORITHM_KEYS
    )
    settings = {key: config[key] for key in keys}
    settings.update(use_wandb=False, save_ckpt_metric="rank_corr")
    core.set_seed(seed)
    with (
        tempfile.TemporaryDirectory() as folder,
        contextlib.redirect_stdout(io.StringIO()),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        save_path = os.path.join(folder, "reference.pt")
        if model_name == "MultiHead":
            model = modules.multi_head_nets.MultiHeadModel(
                n_dim=X.shape[1], n_obj=y.shape[1],
                hidden_size=config["hidden_size"][0], save_path=save_path,
            )
            model.set_kwargs(**tkwargs)
            trainer_func = modules.multi_head_trainer.get_trainer(train_mode)
        else:
            model = modules.end2end_nets.End2EndModel(
                n_dim=X.shape[1], n_obj=y.shape[1],
                hidden_size=config["hidden_size"], save_path=save_path,
            ).to(**tkwargs)
            trainer_func = modules.end2end_trainer.get_trainer(train_mode)
        trainer = trainer_func(forward_model=model, config=settings)
        train, valid, test = modules.data.get_dataloader(
            X, y, X[:1], y[:1], val_ratio=0.9, batch_size=settings["batch_size"]
        )
        trainer.launch(train, valid, test, retrain_model=True)
    return model, trainer


class OfficialGradNormPcGradTests(unittest.TestCase):
    """End2End and MultiHead with GradNorm and PcGrad on unpruned rows."""

    METHODS = {
        "End2End-GradNorm": ("gradnorm", "End2EndGradNormTrainer"),
        "End2End-PcGrad": ("pcgrad", "End2EndPcGradTrainer"),
        "MultiHead-GradNorm": ("gradnorm", "MultiHeadGradNormTrainer"),
        "MultiHead-PcGrad": ("pcgrad", "MultiHeadPcGradTrainer"),
    }

    def setUp(self):
        if not OFFLINE_MOO_ROOT.exists():
            self.skipTest("Off-MOO-Bench is not available.")

    def fit(self, method, data, config, seed):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import fit_official_predictor

        return fit_official_predictor(method, data, config, seed, torch.device("cpu"))

    def test_the_four_methods_are_registered_with_the_upstream_names(self):
        self.assertTrue(set(self.METHODS) <= set(BASELINE_NAMES))
        for method, (block, _) in self.METHODS.items():
            self.assertEqual(TRAINER_METHODS[method][0], block)
            self.assertTrue(
                (OFFLINE_MOO_ROOT / "configs" / "algorithm" / f"{method}.yaml").is_file()
            )
            self.assertIn("unpruned_90_10", current_protocol_version(method, "zdt1"))

    def test_fits_equal_the_upstream_training_calls(self):
        from experiments.DL_MOBO_baseline.official_neural import upstream_modules

        modules = upstream_modules()
        data, seed = _com_data(rows=50), 11
        vallina = dict(
            load_config(Path(__file__).with_name("config.yaml"))["neural"],
            n_epochs=3, batch_size=16, hidden_size=[8, 8],
        )
        for method, (block, trainer_name) in self.METHODS.items():
            with self.subTest(method=method):
                config = _trainer_config(block, n_epochs=3)
                self.assertIs(config["data_pruning"], False)
                predictor = self.fit(method, data, config, seed)
                # No pruning: every row can start the search, and the upstream
                # loader trains on 90% of all rows.
                np.testing.assert_array_equal(predictor.search_rows, np.arange(50))
                self.assertEqual(predictor.fit_size, 45)
                self.assertTrue(predictor.joint)
                model, = predictor.models

                reference, trainer = _reference_joint_model(method, data, config, seed)
                self.assertEqual(type(trainer).__name__, trainer_name)
                self.assertIs(type(model), type(reference))
                own, expected = _joint_weights(model), _joint_weights(reference)
                self.assertEqual(len(own), len(expected))
                self.assertGreater(len(expected), 4)
                for value, target in zip(own, expected):
                    self.assertTrue(np.array_equal(value.numpy(), target.numpy()))

                # The trainer of the method is used, not the Vallina one.
                plain = method.split("-")[0] + "-Vallina"
                plain_model, plain_trainer = _reference_joint_model(
                    plain, data, vallina, seed
                )
                self.assertTrue(type(plain_trainer).__name__.endswith("BaseTrainer"))
                self.assertFalse(all(
                    np.array_equal(a.numpy(), b.numpy())
                    for a, b in zip(own, _joint_weights(plain_model))
                ))

                prediction = predictor.predict(data["X_train"][:4])
                self.assertEqual(prediction.shape, (4, 2))
                self.assertTrue(np.all(np.isfinite(prediction)))
                if method.startswith("MultiHead-"):
                    self.assertIsInstance(model, modules.multi_head_nets.MultiHeadModel)
                    self.assertEqual(predictor.forward_objs, (0, 1))
                    self.assertTrue(
                        all(not head.training for head in model.obj2head.values())
                    )
                else:
                    self.assertIsInstance(model, modules.end2end_nets.End2EndModel)
                    self.assertIsNone(predictor.forward_objs)

    def test_upstream_gradnorm_leaves_its_task_weights_at_one(self):
        """A property of the upstream trainers, recorded and not changed.

        ``launch`` computes the gradient norms from the unweighted task
        losses, so its balancing loss has no path to the task weights: they
        keep their initial value 1, and ``gradnorm_loss.backward()`` adds the
        gradient of the balancing loss to the network instead (pinned commit
        and upstream main ``64773b5``).
        """

        import torch

        data, seed = _com_data(rows=50), 4
        config = _trainer_config("gradnorm", n_epochs=4)
        for method in ("End2End-GradNorm", "MultiHead-GradNorm"):
            with self.subTest(method=method):
                _, trainer = _reference_joint_model(method, data, config, seed)
                weights, = trainer.weight_opt.param_groups[0]["params"]
                self.assertIsNone(weights.grad)
                self.assertTrue(torch.equal(weights.detach(), torch.ones(2)))


def _weights(model):
    """Tensors of a trained model; Tri-Mentoring keeps its proxies in a list."""

    parts = getattr(model, "models", [model])
    return [value for part in parts for value in part.state_dict().values()]


def _reference_models(
    train_mode, data, config, seed, *, task_config=None, set_seed=None,
    prepare=None, bridge=None,
):
    """multiple_models/experiment.py::run from set_seed to trainer.launch."""

    import contextlib
    import io
    import warnings
    from copy import deepcopy

    import torch

    from experiments.DL_MOBO_baseline import core
    from experiments.DL_MOBO_baseline.official_neural import upstream_modules

    modules = upstream_modules()
    upstream_data, nets, trainer_module = (
        modules.data, modules.multiple_nets, modules.multiple_trainer
    )
    tkwargs = upstream_data.tkwargs
    x_all, y_all = data["X_train"], data["y_train"]
    X = (x_all - x_all.mean(axis=0)) / x_all.std(axis=0)
    y = (y_all - y_all.mean(axis=0)) / y_all.std(axis=0)
    keys = TRAINER_METHODS[f"MultipleModels-{train_mode}"][1]
    settings = {key: config[key] for key in keys}
    settings.update(
        use_wandb=False, save_ckpt_metric="rank_corr",
        num_solutions=config[BEST_ROWS_KEY], **(task_config or {}),
    )
    (set_seed or core.set_seed)(seed)
    with (
        tempfile.TemporaryDirectory() as folder,
        contextlib.redirect_stdout(io.StringIO()),
        warnings.catch_warnings(),
        (bridge or contextlib.nullcontext)(trainer_module),
    ):
        warnings.simplefilter("ignore")
        model = nets.MultipleModels(
            n_dim=X.shape[1], n_obj=y.shape[1], train_mode=train_mode,
            hidden_size=config["hidden_size"], save_dir=folder, save_prefix="reference",
        )
        model.set_kwargs(**tkwargs)
        trainer_func = trainer_module.get_trainer(train_mode)
        for which_obj in range(y.shape[1]):
            y0 = y[:, which_obj].copy().reshape(-1, 1)
            settings["which_obj"] = which_obj
            settings["input_shape"] = X[0].shape

            indexs = np.argsort(y0.squeeze())
            index = indexs[: settings["num_solutions"]]
            settings["best_x"] = torch.from_numpy(deepcopy(X[index])).to(**tkwargs)
            settings["best_y"] = torch.from_numpy(deepcopy(y0[index])).to(**tkwargs)

            settings["x"] = torch.from_numpy(deepcopy(X)).to(**tkwargs)
            settings["y"] = torch.from_numpy(deepcopy(y0)).to(**tkwargs)

            trainer = trainer_func(
                model=list(model.obj2model.values())[which_obj], config=settings
            )
            if prepare is not None:
                prepare(trainer)
            train, valid, test = upstream_data.get_dataloader(
                X, y0, X[:1], y0[:1], val_ratio=0.9, batch_size=settings["batch_size"]
            )
            trainer.launch(train, valid, test, retrain_model=True)
        return list(model.obj2model.values())


class OfficialTrainerTests(unittest.TestCase):
    """IOM, RoMA, ICT and Tri-Mentoring: the upstream trainers on unpruned rows."""

    def setUp(self):
        if not OFFLINE_MOO_ROOT.exists():
            self.skipTest("Off-MOO-Bench is not available.")

    def assert_same_weights(self, ours, theirs):
        self.assertEqual(len(ours), len(theirs))
        for mine, reference in zip(ours, theirs):
            own, expected = _weights(mine), _weights(reference)
            self.assertTrue(expected)
            self.assertEqual(len(own), len(expected))
            for value, target in zip(own, expected):
                self.assertTrue(np.array_equal(value.numpy(), target.numpy()))

    def fit(self, method, data, config, seed, **options):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import fit_official_predictor

        predictor = fit_official_predictor(
            method, data, config, seed, torch.device("cpu"), **options
        )
        np.testing.assert_array_equal(predictor.search_rows, np.arange(len(data["X_train"])))
        self.assertEqual(predictor.fit_size, int(0.9 * len(data["X_train"])))
        prediction = predictor.predict(data["X_train"][:4])
        self.assertEqual(prediction.shape, (4, data["y_train"].shape[1]))
        self.assertTrue(np.all(np.isfinite(prediction)))
        return predictor

    def test_roma_equals_the_upstream_training_calls(self):
        from experiments.DL_MOBO_baseline.official_neural import upstream_modules

        data, seed = _com_data(rows=50), 5
        config = _trainer_config("roma", warmup_epochs=2, updates=2)
        fitted = {}
        # RoMA perturbs the training designs unless the task file says
        # is_discrete; the entry comes from the upstream task configuration.
        for name, task_config in (("continuous", {}), ("discrete", {"is_discrete": True})):
            predictor = self.fit(
                "MultipleModels-RoMA", data, config, seed, task_config=task_config
            )
            self.assertTrue(all(
                isinstance(model, upstream_modules().multiple_nets.RoMAModel)
                for model in predictor.models
            ))
            self.assert_same_weights(
                predictor.models,
                _reference_models("RoMA", data, config, seed, task_config=task_config),
            )
            fitted[name] = _weights(predictor.models[0])
        self.assertFalse(all(
            np.array_equal(a.numpy(), b.numpy())
            for a, b in zip(fitted["continuous"], fitted["discrete"])
        ))
        # Upstream's update steps act on a copy of the model and on the
        # solution particles; the model that is searched stays as it was.
        warmed_up = self.fit(
            "MultipleModels-RoMA", data, dict(config, updates=0), seed,
            task_config={"is_discrete": True},
        )
        for a, b in zip(fitted["discrete"], _weights(warmed_up.models[0])):
            self.assertTrue(np.array_equal(a.numpy(), b.numpy()))

    def test_trimentoring_equals_the_upstream_training_calls(self):
        from experiments.DL_MOBO_baseline.official_neural import (
            upstream_modules,
            upstream_utils,
        )

        data, seed = _com_data(rows=50), 9
        config = _trainer_config("trimentoring", Tmax=2, topk=3)
        predictor = self.fit("MultipleModels-TriMentoring", data, config, seed)
        # The trainer returns to the seed of the run after each proxy.
        self.assertEqual(upstream_utils().now_seed, seed)
        for model in predictor.models:
            self.assertIsInstance(model, upstream_modules().multiple_nets.TriMentoringModel)
            self.assertEqual([proxy.seed for proxy in model.models], [2024, 2025, 2026])
        self.assert_same_weights(
            predictor.models,
            _reference_models(
                "TriMentoring", data, config, seed, set_seed=upstream_utils().set_seed
            ),
        )
        # The mentoring steps change the proxies that NSGA-II later queries.
        untouched = self.fit(
            "MultipleModels-TriMentoring", data, dict(config, Tmax=0), seed
        )
        self.assertFalse(all(
            np.array_equal(a.numpy(), b.numpy())
            for a, b in zip(_weights(predictor.models[0]), _weights(untouched.models[0]))
        ))

    def test_ict_equals_the_upstream_training_calls_with_the_device_bridge(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import (
            sort_on_run_device,
            upstream_modules,
            upstream_utils,
        )

        modules = upstream_modules()
        trainer_module = modules.multiple_trainer
        data, seed = _com_data(rows=50), 13
        # K is the 128 that upstream's co-teaching loss is written for.
        config = _trainer_config("ict", Tmax=2)
        self.assertEqual(config["K"], 128)
        predictor = self.fit("MultipleModels-ICT", data, config, seed)
        self.assertEqual(upstream_utils().now_seed, seed)
        for model in predictor.models:
            self.assertIsInstance(model, modules.multiple_nets.ICTModel)
            self.assertEqual([proxy.seed for proxy in model.models], [2024, 2025, 2026])
        self.assertIs(trainer_module.get_trainer("ICT"), trainer_module.ICTTrainer)
        device = modules.data.tkwargs["device"]
        self.assert_same_weights(
            predictor.models,
            _reference_models(
                "ICT", data, config, seed, set_seed=upstream_utils().set_seed,
                prepare=lambda trainer: sort_on_run_device(trainer, trainer_module, device),
            ),
        )
        # The bridge leaves the module as it found it.
        self.assertIs(trainer_module.np, np)
        # The mentoring steps change the proxies that NSGA-II later queries.
        untouched = self.fit("MultipleModels-ICT", data, dict(config, Tmax=0), seed)
        self.assertFalse(all(
            np.array_equal(a.numpy(), b.numpy())
            for a, b in zip(_weights(predictor.models[0]), _weights(untouched.models[0]))
        ))
        if not torch.cuda.is_available():
            # Upstream's ``.cuda()`` stops the unbridged trainer here.
            with self.assertRaises((AssertionError, RuntimeError)):
                _reference_models(
                    "ICT", data, config, seed, set_seed=upstream_utils().set_seed
                )

    def test_ict_bridge_only_moves_the_sorted_indices(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import _RunDeviceNumpy

        proxy = _RunDeviceNumpy(np, torch.device("cpu"))
        self.assertIs(proxy.random, np.random)
        self.assertEqual(proxy.pi, np.pi)
        losses = torch.tensor([0.3, 0.1, 0.2])
        index = proxy.argsort(losses).cuda()
        self.assertIsInstance(index, torch.Tensor)
        self.assertEqual(index.tolist(), np.argsort(losses.numpy()).tolist())
        self.assertEqual(index.device, torch.device("cpu"))

    def test_iom_equals_the_upstream_training_calls_with_the_bridges(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import (
            apply_updates_after_backward,
            track_particle_gradient,
            upstream_modules,
            vector_rank_correlation,
        )

        class DataStepAdam:
            """Adam that writes its update through ``.data``.

            Optimizers did so before torch 1.5.  ``.data`` shares the storage
            of a parameter and has a version counter of its own, so the
            update leaves no mark on the parameter.
            """

            def __init__(self, optimizer):
                (group,) = optimizer.param_groups
                self.parameters = list(group["params"])
                self.proxies = [parameter.data for parameter in self.parameters]
                self.optimizer = torch.optim.Adam(self.proxies, **{
                    key: group[key] for key in ("lr", "betas", "eps", "weight_decay", "amsgrad")
                })

            def zero_grad(self):
                for parameter in self.parameters:
                    parameter.grad = None

            def step(self):
                for parameter, proxy in zip(self.parameters, self.proxies):
                    proxy.grad = parameter.grad
                self.optimizer.step()

        def write_updates_through_data(trainer):
            for name in ("forward_opt", "rep_opt", "discriminator_opt"):
                setattr(trainer, name, DataStepAdam(getattr(trainer, name)))

        def in_order_with_moving_particles(trainer):
            write_updates_through_data(trainer)
            track_particle_gradient(trainer, upstream_modules().multiple_trainer)

        def accumulated_after_the_step(trainer):
            apply_updates_after_backward(trainer, accumulate=True)

        def reference(prepare):
            return _reference_models(
                "IOM", data, config, seed, prepare=prepare, bridge=vector_rank_correlation,
            )

        data, seed = _com_data(rows=50), 3
        config = _trainer_config("iom")
        # The default run: the upstream statements in their order, with their
        # gradient sums and with particles that stay on their rows.
        self.assertIs(config["keep_upstream_update_order"], True)
        self.assertIs(config["keep_upstream_gradient_accumulation"], True)
        self.assertIs(config["keep_upstream_fixed_particles"], True)
        predictor = self.fit("MultipleModels-IOM", data, config, seed)
        self.assertTrue(all(
            isinstance(model, upstream_modules().multiple_nets.InvariantObjectiveModel)
            for model in predictor.models
        ))
        self.assert_same_weights(predictor.models, reference(write_updates_through_data))
        # Without a bridge torch stops the upstream step at its second
        # backward pass.
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            reference(None)

        # Each switch selects between upstream's statement and its bridge.
        variants = {
            "moving particles": (
                dict(config, keep_upstream_fixed_particles=False),
                in_order_with_moving_particles,
            ),
            "updates after the step": (
                dict(config, keep_upstream_update_order=False),
                accumulated_after_the_step,
            ),
            "own gradients after the step": (
                dict(
                    config, keep_upstream_update_order=False,
                    keep_upstream_gradient_accumulation=False,
                ),
                apply_updates_after_backward,
            ),
        }
        for name, (settings, prepare) in variants.items():
            with self.subTest(variant=name):
                other = self.fit("MultipleModels-IOM", data, settings, seed)
                self.assert_same_weights(other.models, reference(prepare))
                self.assertFalse(all(
                    np.array_equal(a.numpy(), b.numpy())
                    for a, b in zip(_weights(predictor.models[0]), _weights(other.models[0]))
                ))
        # The upstream order cannot be combined with separate gradients.
        with self.assertRaisesRegex(ValueError, "keep_upstream_gradient_accumulation"):
            self.fit(
                "MultipleModels-IOM", data,
                dict(config, keep_upstream_gradient_accumulation=False), seed,
            )

    def test_iom_particles_follow_the_gradient_of_the_predicted_score(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import (
            apply_updates_after_backward,
            track_particle_gradient,
            upstream_modules,
            vector_rank_correlation,
        )

        trainer_module = upstream_modules().multiple_trainer
        trainers = []

        def keep(trainer):
            apply_updates_after_backward(trainer)
            trainers.append(trainer)

        _reference_models(
            "IOM", _com_data(rows=50), _trainer_config("iom"), 3,
            prepare=keep, bridge=vector_rank_correlation,
        )
        trainer = trainers[0]
        self.assertEqual(trainer.entropy_coefficient, 0.0)
        # The upstream defect: two epochs of training left every particle on
        # its offline row, and one more upstream step does the same.
        self.assertTrue(torch.equal(trainer.g, trainer.g0))
        trainer.optimize(trainer.g, 1)
        self.assertTrue(torch.equal(trainer.g, trainer.g0))

        start = trainer.g.detach().clone().requires_grad_(True)
        representation = trainer.rep_model(start)
        representation = representation / (
            torch.sqrt(torch.sum(representation**2, dim=-1, keepdim=True) + 1e-6) + 1e-6
        )
        gradient = torch.autograd.grad(trainer.forward_model(representation).sum(), start)[0]
        self.assertGreater(float(gradient.abs().max()), 0.0)
        expected = start.detach() - trainer.particle_lr * gradient

        track_particle_gradient(trainer, trainer_module)
        moved = trainer.optimize(trainer.g, 1)
        self.assertIs(moved, trainer.g)
        self.assertTrue(torch.equal(moved, expected))
        self.assertIsNone(moved.grad_fn)
        # The upstream module has its own torch again, also after an error.
        self.assertIs(trainer_module.torch, torch)
        with self.assertRaises(TypeError):
            trainer.optimize(trainer.g, None)
        self.assertIs(trainer_module.torch, torch)

    def test_upstream_iom_step_stops_without_the_two_bridges(self):
        """The two upstream defects that the IOM bridges exist for."""

        from experiments.DL_MOBO_baseline.official_neural import vector_rank_correlation

        data, config = _com_data(rows=50), _trainer_config("iom", n_epochs=1)
        with self.assertRaises(IndexError):
            _reference_models("IOM", data, config, 3)
        with self.assertRaisesRegex(RuntimeError, "inplace operation"):
            _reference_models("IOM", data, config, 3, bridge=vector_rank_correlation)

    def test_iom_updates_use_the_gradient_of_the_preceding_loss(self):
        import torch

        from experiments.DL_MOBO_baseline.official_neural import apply_updates_after_backward

        def step(bridge):
            forward, rep, discriminator = (
                torch.nn.Parameter(torch.tensor(value)) for value in (2.0, 3.0, 5.0)
            )
            optimizers = [
                torch.optim.SGD([parameter], lr=1.0)
                for parameter in (forward, rep, discriminator)
            ]
            trainer = SimpleNamespace(
                forward_opt=optimizers[0], rep_opt=optimizers[1],
                discriminator_opt=optimizers[2],
            )

            def train_step(x, y, statistics):
                # Order of the statements in the upstream train_step.
                d_loss = rep * discriminator
                total_loss = forward * rep - 2.0 * d_loss
                for optimizer in optimizers:
                    optimizer.zero_grad()
                total_loss.backward(retain_graph=True)
                trainer.forward_opt.step()
                total_loss.backward(retain_graph=True)
                trainer.rep_opt.step()
                d_loss.backward(retain_graph=True)
                trainer.discriminator_opt.step()
                return statistics

            trainer.train_step = train_step
            if bridge is not None:
                apply_updates_after_backward(trainer, accumulate=bridge)
            trainer.train_step(None, None, {})
            return forward.item(), rep.item(), discriminator.item()

        with self.assertRaisesRegex(RuntimeError, "inplace operation"):
            step(None)
        # d total/d forward = 3, d total/d rep = 2 - 2 * 5, d d_loss/d discriminator = 3
        self.assertEqual(step(False), (2.0 - 3.0, 3.0 + 8.0, 5.0 - 3.0))
        # .grad summed over the calls: 3, 2 * (-8), 2 * (-2 * 3) + 3
        self.assertEqual(step(True), (2.0 - 3.0, 3.0 + 16.0, 5.0 + 9.0))

    def test_best_rows_are_the_lowest_values_of_each_objective(self):
        from experiments.DL_MOBO_baseline import official_neural

        data, config = _com_data(rows=50), _trainer_config("roma", warmup_epochs=1, updates=0)
        seen = []
        modules = official_neural.upstream_modules()
        original = modules.multiple_trainer.get_trainer("RoMA")

        def trainer_class(model, config):
            seen.append({key: config[key].clone() for key in ("best_x", "best_y", "x", "y")})
            return original(model=model, config=config)

        with patch.object(modules.multiple_trainer, "get_trainer", return_value=trainer_class):
            self.fit("MultipleModels-RoMA", data, dict(config, num_solutions=7), 1)
        self.assertEqual(len(seen), 2)
        y = data["y_train"]
        standardized = (y - y.mean(axis=0)) / y.std(axis=0)
        for which_obj, tensors in enumerate(seen):
            order = np.argsort(standardized[:, which_obj])[:7]
            np.testing.assert_allclose(
                tensors["best_y"].numpy()[:, 0], standardized[order, which_obj], rtol=1e-6
            )
            self.assertEqual(tuple(tensors["best_x"].shape), (7, 3))
            # All rows, not the training part of the 90/10 split.
            self.assertEqual(tuple(tensors["x"].shape), (50, 3))
            self.assertEqual(tuple(tensors["y"].shape), (50, 1))

    def test_task_entries_come_from_the_upstream_task_files(self):
        from experiments.DL_MOBO_baseline.official_neural import upstream_task_config
        from src.discrete_benchmark import PERMUTATION_ASSETS
        from src.problem_specs import DISCRETE_DEFAULT_PROBLEMS, EXPERIMENT_PROBLEMS

        continuous = [name for name in EXPERIMENT_PROBLEMS if name != "molecule"]
        problems = (*continuous, *DISCRETE_DEFAULT_PROBLEMS)
        self.assertEqual(len(problems), 56)
        for problem in problems:
            with self.subTest(problem=problem):
                entries = upstream_task_config(problem)
                # The entry that run_group passes on as normalize_x.
                self.assertEqual(entries["normalize_xs"], problem not in PERMUTATION_ASSETS)
                if problem in PERMUTATION_ASSETS:
                    self.assertIs(entries["is_discrete"], True)
                elif problem in continuous:
                    self.assertNotIn("is_discrete", entries)
        self.assertIs(upstream_task_config("c10mop1")["is_discrete"], True)
        # Upstream's file of this task has no is_discrete entry.
        self.assertNotIn("is_discrete", upstream_task_config("nb201_test"))


class OfficialMoboTests(unittest.TestCase):
    def test_discrete_search_has_the_generations_of_the_run(self):
        from experiments.DL_MOBO_baseline import core
        from src.discrete_benchmark import PERMUTATION_ASSETS

        config = load_config(Path(__file__).with_name("config.yaml"))
        permutation = next(iter(PERMUTATION_ASSETS))
        for problem in (permutation, "c10mop1"):
            self.assertEqual(
                core.discrete_mobo_generations(
                    problem, config["mobo"], config["optimizer"]["n_gen"]
                ),
                100,
            )
            self.assertEqual(core.discrete_mobo_generations(problem, config["mobo"], 7), 7)
        # A number in the configuration is kept; upstream's is 200.
        upstream = {**config["mobo"], "permutation_n_gen": 200, "sequence_n_gen": 150}
        core.check_mobo_config(upstream)
        self.assertEqual(core.discrete_mobo_generations(permutation, upstream, 100), 200)
        self.assertEqual(core.discrete_mobo_generations("c10mop1", upstream, 100), 150)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            core.check_mobo_config({**config["mobo"], "sequence_n_gen": 0})
        with self.assertRaisesRegex(ValueError, "must be positive"):
            core.check_mobo_config({**config["mobo"], "train_gp_data_size": 0})

    def test_continuous_solver_is_the_upstream_class(self):
        from experiments.DL_MOBO_baseline import official_mobo

        ours = Path(official_mobo.__file__).read_text(encoding="utf-8")
        theirs = _upstream_source("off_moo_baselines/mobo/mobo_vallina.py")
        self.assertEqual(
            _definition(ours, "MOBOContinuous"), _definition(theirs, "MOBOContinuous")
        )

    def test_normalization_follows_upstream_unless_switched_off(self):
        from experiments.DL_MOBO_baseline import official_mobo

        rng = np.random.default_rng(0)
        lower, upper, nadir = np.ones(3), np.full(3, 3.0), np.array([3.0, 9.0])
        # The range of the dataset is narrower than the box in the last column.
        x_min, x_max = lower.copy(), np.array([3.0, 3.0, 1.5])
        x = x_min + rng.random((12, 3)) * (x_max - x_min)
        y = np.column_stack((x[:, 0], 4.0 - x[:, 0] + x[:, 1:].sum(axis=1)))
        data = {"X_train": x, "y_train": y}
        settings = {"train_gp_data_size": 8, "permutation_n_gen": 200, "sequence_n_gen": 200}

        def fitted(keep, dataset_range=None):
            return official_mobo.fit_mobo_predictor(
                data, {**settings, "keep_upstream_normalization": keep},
                1, "cpu", lower, upper, nadir, 2, dataset_range=dataset_range,
            )

        upstream = fitted(True, (x_min, x_max))
        self.assertEqual(len(upstream.baseline_x), 8)
        # experiment.py: the designs are normalized by the range of the
        # dataset, so mapping them back by that range gives offline rows.
        normalized = upstream.solver.X_init.cpu().numpy()
        self.assertTrue(np.all((normalized >= 0.0) & (normalized <= 1.0)))
        back = x_min + (x_max - x_min) * normalized
        distance = np.abs(back[:, None, :] - x[None, :, :]).max(axis=2).min(axis=1)
        np.testing.assert_allclose(distance, 0.0, atol=1e-5)
        # Objectives in [0, 1], negated for maximization.
        self.assertTrue(float(upstream.solver.Y_init.min()) >= -1.0)
        self.assertTrue(float(upstream.solver.Y_init.max()) <= 0.0)
        # Upstream: bounds of the raw problem and the raw reference point.
        np.testing.assert_allclose(upstream.solver.bounds.numpy(), [lower, upper])
        np.testing.assert_allclose(upstream.solver.ref_point.numpy(), -1.1 * nadir, rtol=1e-6)
        # The solver returns candidates inside the problem bounds, and
        # experiment.py maps them back by the range of the dataset.
        solved = np.array([[1.0, 2.0, 1.0], [3.0, 1.5, 1.2]])
        upstream.solver.run = lambda: solved
        np.testing.assert_allclose(
            official_mobo.optimize_mobo(upstream, 5),
            np.clip(x_min + (x_max - x_min) * solved, lower, upper),
        )
        del upstream.solver.run
        candidates = official_mobo.optimize_mobo(upstream, 5)
        self.assertEqual(candidates.shape, (2, 3))
        # The second normalization sends the first two columns above the box,
        # and the clamp of Task.predict returns the upper bound there.  The
        # last column stays inside the range of the dataset, [1.5, 2.5].
        np.testing.assert_allclose(candidates[:, :2], np.tile(upper[:2], (2, 1)))
        self.assertTrue(np.all((candidates[:, 2] >= 1.5) & (candidates[:, 2] <= 2.5)))
        with self.assertRaisesRegex(ValueError, "design range of the upstream dataset"):
            fitted(True)

        repaired = fitted(False)
        np.testing.assert_allclose(repaired.solver.bounds.numpy(), [np.zeros(3), np.ones(3)])
        expected = -1.1 * (nadir - y.min(axis=0)) / (y.max(axis=0) - y.min(axis=0))
        np.testing.assert_allclose(repaired.solver.ref_point.numpy(), expected, rtol=1e-6)
        candidates = official_mobo.optimize_mobo(repaired, 5)
        self.assertTrue(np.all((candidates >= lower) & (candidates <= upper)))
        self.assertFalse(np.allclose(candidates, np.tile(upper, (2, 1))))
        # The GP reproduces the raw objectives of its own eight training rows.
        from src.off_moo_selection import get_N_nondominated_index

        rows = get_N_nondominated_index(y, 8)
        np.testing.assert_allclose(repaired.predict(x[rows]), y[rows], atol=0.3)

    def test_nasbench201test_runs_the_continuous_solver_on_logits(self):
        from experiments.DL_MOBO_baseline import core
        from experiments.DL_MOBO_baseline.test_search_space import _discrete_dataset

        # The helper also puts upstream on the import path.
        dataset = _discrete_dataset([3, 3, 3])
        from off_moo_bench.task_set import CONTINUOUSTASKS, MONASLogits, SEQUENCETASKS

        # Upstream's task table lists the logits task with the continuous ones.
        self.assertEqual(MONASLogits, ["NASBench201Test-Exact-v0"])
        self.assertIn(MONASLogits[0], CONTINUOUSTASKS)
        self.assertNotIn(MONASLogits[0], SEQUENCETASKS)
        settings = {
            "train_gp_data_size": 8, "permutation_n_gen": 200, "sequence_n_gen": 200,
            "keep_upstream_normalization": True, "keep_upstream_categorical_kernel": True,
            "keep_upstream_logits_route": True, "keep_upstream_final_designs": True,
            "keep_upstream_to_integers": True,
        }
        core.check_mobo_config(settings)
        self.assertTrue(core.mobo_searches_logits("nasbench201test", settings))
        self.assertFalse(core.mobo_searches_logits("c10mop1", settings))
        self.assertFalse(core.mobo_searches_logits(
            "nasbench201test", {**settings, "keep_upstream_logits_route": False}
        ))

        every = np.array([[a, b, c] for a in range(3) for b in range(3) for c in range(3)])
        pool = every[np.random.default_rng(3).permutation(len(every))]
        task = SimpleNamespace(
            problem=SimpleNamespace(
                name="nasbench201test", n_var=3, xl=np.zeros(3), xu=np.full(3, 2.0)
            ),
            x=pool[:15], x_test=pool[15:], dataset=dataset,
            to_logits=dataset.to_logits, to_integers=dataset.to_integers,
            nadir_point=np.array([2.0, 6.0]),
        )
        x = pool[:12]
        y = np.column_stack((x[:, 0], 6.0 - x.sum(axis=1))).astype(float)
        encode_x = core.logits_encoder(task)
        width = encode_x(x).shape[1]
        self.assertEqual(width, 9)
        predictor = core.fit_mobo_predictor(
            {"X_train": x, "y_train": y}, settings, 1, "cpu", task, 3, encode_x=encode_x
        )
        # The GP sees the logits, normalized by their range in the dataset.
        x_min, x_max = core.dataset_bounds(task, encode_x)
        normalized = predictor.solver.X_init.cpu().numpy()
        self.assertEqual(normalized.shape, (8, width))
        self.assertTrue(np.all((normalized >= 0.0) & (normalized <= 1.0)))
        back = x_min + (x_max - x_min) * normalized
        distance = np.abs(back[:, None, :] - encode_x(x)[None, :, :]).max(axis=2).min(axis=1)
        np.testing.assert_allclose(distance, 0.0, atol=1e-5)
        # Every logit column has the bounds of upstream's problem, 0 and 1.
        np.testing.assert_allclose(
            predictor.solver.bounds.numpy(), [np.zeros(width), np.ones(width)]
        )
        np.testing.assert_allclose(
            predictor.solver.ref_point.numpy(), -1.1 * task.nadir_point, rtol=1e-6
        )
        # Predictions take designs, not logits.
        self.assertEqual(predictor.predict(x).shape, (12, 2))
        # The candidates go back by the range of the dataset and are decoded
        # position by position, as the DNN baselines decode.
        solved = np.random.default_rng(4).random((5, width))
        predictor.solver.run = lambda: solved
        candidates, evaluations = core.optimize_mobo(predictor, task, 5)
        logits = (x_min + (x_max - x_min) * solved).astype(np.float32)
        np.testing.assert_array_equal(
            candidates,
            core.aligned_to_integers(dataset, logits, task.problem.xl, task.problem.xu),
        )
        self.assertTrue(np.isnan(evaluations))
        # experiment.py: through to_integers, evaluated as they are.
        upstream, _ = core.optimize_mobo(
            predictor, task, 5,
            keep_upstream_final_designs=True, keep_upstream_to_integers=True,
        )
        np.testing.assert_array_equal(upstream, np.asarray(dataset.to_integers(logits)))
        self.assertFalse(np.array_equal(upstream, candidates))
        del predictor.solver.run
        candidates, _ = core.optimize_mobo(predictor, task, 5)
        self.assertEqual(candidates.shape, (3, 3))
        self.assertTrue(np.all((candidates >= 0) & (candidates <= 2)))
        np.testing.assert_array_equal(candidates, np.rint(candidates))

    def test_returned_designs_follow_the_shared_rule_unless_upstream_is_selected(self):
        from experiments.DL_MOBO_baseline import core, official_mobo
        from src.discrete_benchmark import DiscreteBenchmarkProblem, oracle_judges_bounds
        from src.opt_problem import build_problem

        # MO-Portfolio: every method returns repaired portfolios.
        portfolio = build_problem("mo-portfolio")
        width = portfolio.n_var
        solved = 0.01 + 0.5 * np.random.default_rng(5).random((4, width))
        predictor = official_mobo.OfficialMoboPredictor(
            solver=SimpleNamespace(run=lambda: solved),
            x_scaler=core.BoundsScaler(lower=np.zeros(width), span=np.ones(width)),
            y_scaler=None, lower=np.zeros(width), upper=np.ones(width),
        )
        task = SimpleNamespace(problem=portfolio)
        repaired = core.optimize_mobo(predictor, task, 1)[0]
        np.testing.assert_allclose(repaired.sum(axis=1), 1.0)
        self.assertFalse(np.allclose(solved.sum(axis=1), 1.0))
        # experiment.py evaluates the clamped candidates as they are.
        np.testing.assert_allclose(
            core.optimize_mobo(predictor, task, 1, keep_upstream_final_designs=True)[0],
            solved,
        )

        # An architecture outside the bounds reaches the oracle only inside
        # oracle_judges_bounds; elsewhere it stays an error.
        problem = object.__new__(DiscreteBenchmarkProblem)
        problem.name, problem.n_var = "in1kmop1", 2
        problem.xl, problem.xu = np.array([1.0, 0.0]), np.array([3.0, 2.0])
        problem._evaluate_architectures = lambda x: np.where(
            (x < problem.xl).any(axis=1, keepdims=True), np.inf, 1.0
        ) * np.ones((len(x), 2))
        designs = np.array([[1, 0], [0, 2]])
        with self.assertRaisesRegex(ValueError, "Out-of-bounds"):
            problem._evaluate(designs, {})
        out = {}
        with oracle_judges_bounds(problem):
            problem._evaluate(designs, out)
        np.testing.assert_array_equal(np.isfinite(out["F"]).all(axis=1), [True, False])
        self.assertFalse(problem.oracle_judges_bounds)
        with self.assertRaisesRegex(ValueError, "Out-of-bounds"):
            problem._evaluate(designs, {})
        # A permutation or sequence task keeps the check.
        problem.name = "bitsp20"
        with oracle_judges_bounds(problem), self.assertRaisesRegex(ValueError, "Out-of-bounds"):
            problem._evaluate(designs, {})

    def test_discrete_models_use_the_upstream_rows_and_objective_scale(self):
        import torch

        from experiments.DL_MOBO_baseline.discrete_mobo import fit_discrete_mobo_predictor
        from src.off_moo_selection import get_N_nondominated_index

        rng = np.random.default_rng(1)
        settings = {"train_gp_data_size": 10, "keep_upstream_categorical_kernel": False}
        tours = np.array([rng.permutation(6) for _ in range(14)], dtype=float)
        codes = rng.integers(0, 4, size=(14, 5)).astype(float)
        y = rng.random((14, 2)) * [10.0, 0.1] + [5.0, -3.0]
        scaled = (y - y.min(axis=0)) / (y.max(axis=0) - y.min(axis=0))
        # experiment.py: ``torch.Tensor(y)``, single precision, then double.
        rounded = torch.Tensor(scaled).double().numpy()
        np.testing.assert_allclose(rounded, scaled, rtol=1e-6)
        rows = get_N_nondominated_index(rounded, 10)
        for problem, x in (("bitsp20", tours), ("regex", codes)):
            with self.subTest(problem=problem):
                predictor = fit_discrete_mobo_predictor(
                    problem, {"X_train": x, "y_train": y}, settings, 3, torch.device("cpu"),
                )
                np.testing.assert_array_equal(predictor.baseline_x.numpy(), x[rows])
                targets = predictor.model.train_targets
                targets = torch.stack(targets, dim=-1) if problem == "bitsp20" else targets.T
                np.testing.assert_array_equal(targets.numpy(), rounded[rows])
                self.assertEqual(predictor.predict(x).shape, (14, 2))
                self.assertEqual(predictor.lower_confidence_bound(x[:3]).shape, (3, 2))

    def test_gp_rows_are_selected_on_the_single_precision_objectives(self):
        """Upstream selects the GP rows after ``torch.Tensor(y)`` has rounded
        the objectives to single precision.  A tie that the rounding makes
        changes the rows of the last front that enters the GP."""

        import torch

        from experiments.DL_MOBO_baseline.discrete_mobo import (
            fit_discrete_mobo_predictor, upstream_solver_inputs,
        )
        from src.off_moo_selection import get_N_nondominated_index

        # Min-max normalized already.  Row 3 beats row 2 on the first
        # objective by 1e-9, which single precision does not hold: in double
        # precision row 3 is in the first front, after the rounding row 2
        # dominates it and it is the middle row of the second front.
        y = np.array([
            [0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.5 - 1e-9, 0.6],
            [0.1, 1.0], [0.6, 0.51],
        ])
        designs = np.array([np.roll(np.arange(6), shift) for shift in range(6)], dtype=float)
        x_init, y_init = upstream_solver_inputs(designs, y)
        np.testing.assert_array_equal(x_init, designs)
        self.assertEqual((y_init.dtype, y_init[3, 0]), (np.float64, 0.5))
        np.testing.assert_array_equal(y_init, y.astype(np.float32).astype(np.float64))
        self.assertIn(3, get_N_nondominated_index(y, 4))
        rows = get_N_nondominated_index(y_init, 4)
        self.assertNotIn(3, rows)
        settings = {"train_gp_data_size": 4, "keep_upstream_categorical_kernel": False}
        for problem in ("bitsp20", "regex"):
            with self.subTest(problem=problem):
                predictor = fit_discrete_mobo_predictor(
                    problem, {"X_train": designs, "y_train": y}, settings, 3,
                    torch.device("cpu"),
                )
                # Rows and targets of the GP are those of the rounded values.
                np.testing.assert_array_equal(predictor.baseline_x.numpy(), designs[rows])
                targets = predictor.model.train_targets
                targets = torch.stack(targets, dim=-1) if problem == "bitsp20" else targets.T
                np.testing.assert_array_equal(targets.numpy(), y_init[rows])

    def test_categorical_kernel_equals_the_upstream_kernel(self):
        """``divide_by_rows`` computes upstream ``TransformedCategorical.forward``
        on the inputs of a GP that is a batch over the objectives."""

        import torch
        from gpytorch.kernels import Kernel

        from experiments.DL_MOBO_baseline.discrete_mobo import TransformedCategoricalKernel

        scope = {
            "torch": torch, "Kernel": Kernel,
            "tkwargs": {"dtype": torch.double, "device": torch.device("cpu")},
        }
        source = _upstream_source("off_moo_baselines/mobo/kernel.py")
        for name in ("CategoricalOverlap", "TransformedCategorical"):
            node = next(
                node for node in ast.parse(source).body
                if isinstance(node, ast.ClassDef) and node.name == name
            )
            exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), scope)

        rng = np.random.default_rng(4)
        # (objectives, rows, positions): 5 rows against 3 rows of 6 positions.
        left = torch.tensor(rng.integers(0, 3, size=(2, 5, 6)), dtype=torch.double)
        right = torch.tensor(rng.integers(0, 3, size=(2, 3, 6)), dtype=torch.double)
        theirs = scope["TransformedCategorical"]().double()
        ours = TransformedCategoricalKernel(divide_by_rows=True).double()
        with torch.no_grad():
            expected = theirs.forward(left, right)
            actual = ours.forward(left, right)
            self.assertEqual(tuple(actual.shape), (2, 5, 3))
            np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-12)
            # The divisor is the number of rows of the first argument.
            count = (left.unsqueeze(-2) != right.unsqueeze(-3)).sum(dim=-1)
            np.testing.assert_allclose(
                actual.numpy(), torch.exp(-ours.lengthscale * count / 5).numpy(), rtol=1e-12
            )
            swapped = ours.forward(right, left)
            self.assertFalse(np.allclose(swapped.numpy(), actual.transpose(-1, -2).numpy()))
            # Four dimensions: upstream does not divide.
            np.testing.assert_allclose(
                ours.forward(left.unsqueeze(0), right.unsqueeze(0)).numpy(),
                theirs.forward(left.unsqueeze(0), right.unsqueeze(0)).numpy(), rtol=1e-12,
            )
            # The other setting does not depend on the number of rows.
            fixed = TransformedCategoricalKernel().double()
            np.testing.assert_allclose(
                fixed.forward(left, right).numpy(),
                torch.exp(-fixed.lengthscale * count / 6).numpy(), rtol=1e-12,
            )

    def test_upstream_categorical_kernel_predicts_in_calls_of_the_population_size(self):
        import torch

        from experiments.DL_MOBO_baseline.discrete_mobo import fit_discrete_mobo_predictor

        rng = np.random.default_rng(5)
        codes = rng.integers(0, 4, size=(14, 5)).astype(float)
        y = rng.random((14, 2)) * [10.0, 0.1] + [5.0, -3.0]
        data = {"X_train": codes, "y_train": y}
        settings = {"train_gp_data_size": 10, "keep_upstream_categorical_kernel": True}
        with self.assertRaisesRegex(ValueError, "population size"):
            fit_discrete_mobo_predictor("regex", data, settings, 3, torch.device("cpu"))
        predictor = fit_discrete_mobo_predictor(
            "regex", data, settings, 3, torch.device("cpu"), query_rows=4,
        )
        self.assertTrue(predictor.model.covar_module.divide_by_rows)
        self.assertEqual(predictor.query_rows, 4)
        new = rng.integers(0, 4, size=(6, 5)).astype(float)
        predicted = predictor.predict(new)
        self.assertEqual(predicted.shape, (6, 2))

        def one_call(rows):
            with torch.no_grad():
                mean = predictor.model.posterior(torch.as_tensor(rows)).mean.numpy()
            return predictor.y_scaler.inverse(mean)

        # Rows 0-3 in one call of four rows; rows 4-5 in a call that is filled
        # up to four rows with copies of the last row.
        np.testing.assert_allclose(predicted[:4], one_call(new[:4]))
        filled = np.vstack((new[4:], new[5:], new[5:]))
        np.testing.assert_allclose(predicted[4:], one_call(filled)[:2])
        # A call with another number of rows evaluates another kernel.
        self.assertFalse(np.allclose(predicted, one_call(new)))
        # A permutation task has the order kernel and no such rule.
        tours = np.array([rng.permutation(6) for _ in range(14)], dtype=float)
        permutation = fit_discrete_mobo_predictor(
            "bitsp20", {"X_train": tours, "y_train": y}, settings, 3, torch.device("cpu"),
            query_rows=4,
        )
        self.assertIsNone(permutation.query_rows)

    def test_order_kernel_equals_the_upstream_kernel(self):
        import torch
        from collections import OrderedDict
        from gpytorch.kernels import Kernel

        from experiments.DL_MOBO_baseline.discrete_mobo import OrderKernel

        scope = {
            "torch": torch, "np": np, "OrderedDict": OrderedDict, "Kernel": Kernel,
            "tkwargs": {"dtype": torch.double, "device": torch.device("cpu")},
        }
        cache = _upstream_source("off_moo_baselines/util/data_structure.py")
        kernels = _upstream_source("off_moo_baselines/mobo/kernel.py")
        for source, name in ((cache, "FeatureCache"), (kernels, "OrderKernel")):
            node = next(
                node for node in ast.parse(source).body
                if isinstance(node, ast.ClassDef) and node.name == name
            )
            exec(compile(ast.Module(body=[node], type_ignores=[]), name, "exec"), scope)
        scope["feature_cache"] = scope["FeatureCache"]()

        rng = np.random.default_rng(2)
        left = torch.tensor(np.array([rng.permutation(7) for _ in range(5)]), dtype=torch.double)
        right = torch.tensor(np.array([rng.permutation(7) for _ in range(4)]), dtype=torch.double)
        theirs = scope["OrderKernel"]().double()
        ours = OrderKernel(7).double()
        with torch.no_grad():
            expected = theirs.forward(left, right)
            actual = ours.forward(left, right)
        # Upstream stores its features in single precision.
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-6)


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
