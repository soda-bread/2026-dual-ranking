from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from pymoo.core.problem import Problem

from experiments.generative_baseline.paretoflow import (
    FLOW_ARGUMENT_KEYS,
    PROXY_ARGUMENT_KEYS,
    FixedStepLoader,
    _DesignRows,
    _OfficialPoolTaskAdapter,
    _quiet,
    design_decoder,
    design_encoder,
    first_occurrences,
    fit_paretoflow,
    generate_paretoflow,
    keep_design_dimension,
    sampler_clips_continuous_task,
    select_solutions,
    selection_indices_of_upstream_main,
    upstream_modules,
    upstream_steps_per_epoch,
    validation_row_count,
)
from experiments.generative_baseline.common import configuration_hash, set_seed
from experiments.generative_baseline.pcd import (
    _ema_decay_at_step,
    _resolved_config,
    _torch_components,
    fit_pcd,
    generate_pcd,
)


def paretoflow_config(**changes):
    config = {
        "fm_hidden_size": 16,
        "fm_sigma": 0.0,
        "fm_prob_path": "icfm",
        "fm_lr": 0.001,
        "fm_epochs": 2,
        "fm_patience": 1,
        "fm_batch_size": 8,
        "fm_validation_size": 16,
        "fm_sampling_steps": 4,
        "fm_gamma": 2.0,
        "fm_threshold": 0.5,
        "fm_O": 2,
        "fm_K": 0,
        "fm_gt": 0.1,
        "fm_distance_metrics": "cosine",
        "fm_init_method": "d_best",
        "fm_adaptive": False,
        "validation_fraction": 0.25,
        "keep_upstream_selection": False,
        "keep_upstream_initial_scores": False,
        "logits_on_category_tasks": True,
        "select_after_decoding": True,
        "clip_every_continuous_task": True,
        "keep_upstream_final_designs": False,
    }
    config.update(changes)
    return config


class ToyProblem(Problem):
    def __init__(self):
        super().__init__(n_var=3, n_obj=2, xl=np.zeros(3), xu=np.ones(3))

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = objectives(x)


class SingleVariableToyProblem(Problem):
    def __init__(self):
        super().__init__(n_var=1, n_obj=2, xl=np.zeros(1), xu=np.ones(1))

    def _evaluate(self, x, out, *args, **kwargs):
        values = np.asarray(x, dtype=float).reshape(-1, 1)
        out["F"] = np.column_stack((values[:, 0] ** 2, (1.0 - values[:, 0]) ** 2))


# Row count of the stand-in for the upstream dataset.  With
# ``paretoflow_config()`` an upstream epoch is ceil((56 - 16) / 8) = 5 steps.
OFFICIAL_ROWS = 56


def objectives(x):
    x = np.asarray(x)
    return np.column_stack((x[:, 0] + 0.1 * x[:, 2], (1.0 - x[:, 0]) + 0.1 * x[:, 1]))


class ModelSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(32, 3))
        cls.data = {
            "X_train": x[:24],
            "y_train": objectives(x[:24]),
            "X_test": x[24:],
            "y_test": objectives(x[24:]),
        }
        cls.task = SimpleNamespace(problem=ToyProblem())
        cls.proxy = {
            "hidden_size": [16, 16],
            "proxies_epochs": 2,
            "proxies_lr": 0.001,
            "proxies_lr_decay": 0.98,
            "proxies_batch_size": 8,
            "proxies_val_ratio": 0.25,
        }

    def test_pcd_fit_and_generate(self):
        config = {
            "width": 16,
            "depth": 1,
            "time_dim": 8,
            "learned_sinusoidal_cond": False,
            "random_fourier_features": True,
            "learned_sinusoidal_dim": 8,
            "layer_norm": False,
            "diffusion_steps": 4,
            "train_steps": 2,
            "batch_size": 8,
            "learning_rate": 0.0003,
            "weight_decay": 0.0,
            "adam_betas": [0.9, 0.99],
            "gradient_clip_norm": 1.0,
            "ema_beta": 0.995,
            "ema_update_every": 10,
            "ema_update_after_step": 100,
            "ema_power": 2.0 / 3.0,
            "cond_drop_prob": 0.15,
            "guidance_scale": 2.5,
            "sigma_min": 0.002,
            "sigma_max": 8.0,
            "sigma_data": 1.0,
            "rho": 7.0,
            "p_mean": -1.2,
            "p_std": 1.2,
            "s_churn": 1.0,
            "s_tmin": 0.05,
            "s_tmax": 5.0,
            "s_noise": 1.003,
            "bins": 4,
            "density_k": 10.0,
            "tau": 0.05,
            "condition_base_points": 4,
            "alpha_range": [0.1, 0.4],
            "condition_noise": 0.0,
        }
        model = fit_pcd(self.data, config, 1, "cpu")
        x, y = generate_pcd(model, self.data, config, 2, 4, self.task)
        self.assertEqual(x.shape, (4, 3))
        self.assertIsNone(y)
        self.assertTrue(np.all(np.isfinite(x)))

    def test_pcd_official_network_layout_and_re_override(self):
        import torch

        _, ConditionalDenoiser, _ = _torch_components()
        synthetic = ConditionalDenoiser(
            3, 2, width=16, depth=2, time_dim=8,
            learned_sinusoidal_cond=False,
            random_fourier_features=True,
            learned_sinusoidal_dim=8,
            layer_norm=False,
        )
        self.assertEqual(synthetic.projection.in_features, 5)
        self.assertEqual(synthetic.projection.out_features, 8)
        self.assertEqual(synthetic.input.in_features, 8)
        self.assertFalse(synthetic.time[0].weights.requires_grad)
        self.assertFalse(
            any(isinstance(module, torch.nn.LayerNorm) for module in synthetic.modules())
        )

        resolved = _resolved_config(
            {"width": 256, "re_overrides": {"width": 512}}, "re21"
        )
        self.assertEqual(resolved["width"], 512)

    def test_pcd_official_ema_decay_schedule(self):
        self.assertAlmostEqual(
            _ema_decay_at_step(101, 100, 0.995, 2.0 / 3.0),
            1.0 - 2.0 ** (-2.0 / 3.0),
        )
        self.assertAlmostEqual(
            _ema_decay_at_step(110, 100, 0.995, 2.0 / 3.0),
            1.0 - 11.0 ** (-2.0 / 3.0),
        )
        self.assertEqual(
            _ema_decay_at_step(100_000, 100, 0.995, 2.0 / 3.0), 0.995
        )

    def test_paretoflow_settings_are_the_upstream_arguments(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import yaml

        upstream_modules("cpu")
        from off_moo_baselines.paretoflow.paretoflow_args import parse_args

        with patch.object(sys, "argv", ["paretoflow"]):
            upstream = vars(parse_args())
        config_path = Path(__file__).resolve().parents[1] / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        for key in FLOW_ARGUMENT_KEYS:
            self.assertEqual(config["paretoflow"][key], upstream[key], key)
        for key in PROXY_ARGUMENT_KEYS:
            self.assertEqual(config["proxy"][key], upstream[key], key)
        # The user's decision of 2026-12-28: the scores of the start designs
        # and the final selection are corrections of the upstream code.
        self.assertIs(config["paretoflow"]["keep_upstream_initial_scores"], False)
        self.assertIs(config["paretoflow"]["keep_upstream_selection"], False)
        # The user's decision of 2026-12-28: logits on the category tasks,
        # and decoded designs without repeats before the selection.
        self.assertIs(config["paretoflow"]["logits_on_category_tasks"], True)
        self.assertIs(config["paretoflow"]["select_after_decoding"], True)

    def test_paretoflow_fit_and_generate(self):
        config = paretoflow_config()
        model = fit_paretoflow(
            self.data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS
        )
        self.assertEqual(model.epochs_trained, 2)
        # Two epochs of five steps each; one pass over the 18 training rows
        # in batches of 8 would be three steps.
        self.assertEqual(model.steps_per_epoch, 5)
        self.assertEqual(model.training_steps, 10)
        self.assertEqual(
            model.best_validation_loss, min(model.validation_loss_history)
        )
        x, y = generate_paretoflow(model, self.data, config, 2, 4, self.task)
        self.assertEqual(x.shape, (4, 3))
        self.assertEqual(y.shape, (4, 2))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_paretoflow_preserves_single_decision_dimension(self):
        x = np.linspace(0.0, 1.0, 24, dtype=float).reshape(-1, 1)
        y = np.column_stack((x[:, 0] ** 2, (1.0 - x[:, 0]) ** 2))
        data = {
            "X_train": x[:18],
            "y_train": y[:18],
            "X_test": x[18:],
            "y_test": y[18:],
        }
        config = paretoflow_config()
        task = SimpleNamespace(problem=SingleVariableToyProblem())

        model = fit_paretoflow(data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS)
        generated_x, generated_y = generate_paretoflow(
            model, data, config, 2, 4, task
        )

        self.assertEqual(generated_x.shape[1], 1)
        self.assertLessEqual(len(generated_x), 4)
        self.assertEqual(generated_y.shape, (len(generated_x), 2))
        self.assertTrue(np.all(np.isfinite(generated_x)))

    def test_one_variable_archive_survives_the_upstream_statements(self):
        """The statements of upstream ``paretoflow_sample`` that lose the
        design dimension, on an archive of one-variable designs."""

        import torch

        start = [(torch.tensor([float(i)]), torch.tensor(float("-inf"))) for i in range(4)]
        candidates = torch.tensor([[10.0], [11.0], [12.0]])
        index = torch.tensor(1)

        # Without the bridge the stored design has no dimension.
        pareto_set = list(start)
        pareto_set[2] = (candidates[index].squeeze(), torch.tensor(0.5))
        with self.assertRaises(RuntimeError):
            torch.stack([pareto_set[i][0] for i in range(4)], dim=0)

        pareto_set = _DesignRows(start, 1)
        pareto_set[2] = (candidates[index].squeeze(), torch.tensor(0.5))
        self.assertEqual([tuple(row[0].shape) for row in pareto_set], [(1,)] * 4)
        self.assertEqual(float(pareto_set[2][1]), 0.5)
        stacked = torch.stack([pareto_set[i][0] for i in range(4)], dim=0).squeeze()
        self.assertEqual(tuple(stacked.shape), (4,))

        data = {"X_train": np.zeros((6, 1)), "y_train": np.zeros((6, 2))}
        task = SimpleNamespace(problem=SingleVariableToyProblem())
        adapter = _OfficialPoolTaskAdapter(
            task, data, SimpleNamespace(x_scaler=None, y_scaler=None, device="cpu")
        )
        restored = adapter.denormalize_x(stacked.cpu().detach().numpy())
        np.testing.assert_array_equal(restored, [[0.0], [1.0], [11.0], [3.0]])

    def test_shape_bridge_leaves_several_variables_unchanged(self):
        import torch

        design = torch.tensor([1.0, 2.0, 3.0])
        rows = _DesignRows([(torch.zeros(3), 0.0)] * 2, 3)
        rows[1] = (design.squeeze(), 1.0)
        self.assertTrue(torch.equal(rows[1][0], design))

        adapter = _OfficialPoolTaskAdapter(
            self.task, self.data, SimpleNamespace(x_scaler=None, y_scaler=None, device="cpu")
        )
        several = np.arange(12.0).reshape(4, 3)
        np.testing.assert_array_equal(adapter.denormalize_x(several), several)
        # One remaining row: upstream's ``squeeze`` drops the row dimension.
        np.testing.assert_array_equal(
            adapter.denormalize_x(several[:1].squeeze()), several[:1]
        )

    def test_sampling_with_the_shape_bridge_equals_the_upstream_call(self):
        """With three variables the sampler returns the same archive inside
        and outside ``keep_design_dimension``."""

        config = paretoflow_config()
        model = fit_paretoflow(self.data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS)
        adapter = _OfficialPoolTaskAdapter(self.task, self.data, model.proxy)

        def sample():
            set_seed(2)
            with _quiet():
                archive, _ = model.flow.paretoflow_sample(
                    list(model.proxy.models),
                    T=int(config["fm_sampling_steps"]),
                    O=int(config["fm_O"]),
                    K=self.data["y_train"].shape[1] + 1,
                    num_solutions=4,
                    distance=str(config["fm_distance_metrics"]),
                    init_method=str(config["fm_init_method"]),
                    g_t=float(config["fm_gt"]),
                    task=adapter,
                    task_name="official-pool",
                    t_threshold=float(config["fm_threshold"]),
                    adaptive=bool(config["fm_adaptive"]),
                    gamma=float(config["fm_gamma"]),
                )
            return archive

        upstream_archive = sample()
        with keep_design_dimension(model.flow):
            self.assertIsInstance(
                model.flow.initialize_pareto_set(
                    2, methods="empty_init"
                ),
                _DesignRows,
            )
            bridged_archive = sample()
        # The hook is removed again: the flow model is reused for every seed.
        self.assertNotIn("initialize_pareto_set", vars(model.flow))
        self.assertEqual(upstream_archive.shape[1], 3)
        np.testing.assert_array_equal(bridged_archive, upstream_archive)

    def test_paretoflow_training_equals_the_upstream_calls(self):
        """The statements of upstream ``train_proxies``, ``train_flow_matching``
        and the loading part of ``sampling``, on the same rows and seed.

        The flow model's loader is the one difference: every epoch takes the
        next ``steps`` batches of the upstream loader, which is passed over
        again whenever it ends.
        """

        import os
        import tempfile

        import torch
        from torch.utils.data import DataLoader

        from experiments.DL_MOBO_baseline.official_neural import upstream_z_score

        config = paretoflow_config(fm_epochs=4, fm_patience=20)
        proxy_config = dict(self.proxy, proxies_epochs=4)
        seed = 5
        model = fit_paretoflow(
            self.data, config, proxy_config, seed, "cpu", OFFICIAL_ROWS
        )
        steps = 5

        upstream = upstream_modules("cpu")
        nets, utils = upstream.nets, upstream.utils
        args = SimpleNamespace(
            seed=seed,
            **proxy_config,
            **{key: config[key] for key in FLOW_ARGUMENT_KEYS},
        )
        X = upstream_z_score(self.data["X_train"]).transform(self.data["X_train"])
        y = upstream_z_score(self.data["y_train"]).transform(self.data["y_train"])
        n_obj = y.shape[1]
        data_size, n_dim = tuple(X.shape)
        with tempfile.TemporaryDirectory() as store, _quiet():
            # train_proxies
            set_seed(args.seed)
            proxies = utils.MultipleModels(
                n_dim=n_dim,
                n_obj=n_obj,
                train_mode="Vallina",
                hidden_size=args.hidden_size,
                save_dir=store,
                save_prefix="MultipleModels-Vallina",
            )
            proxies.set_kwargs(**utils.tkwargs)
            for which_obj in range(n_obj):
                y0 = y[:, which_obj].copy().reshape(-1, 1)
                trainer = utils.SingleModelBaseTrainer(
                    model=list(proxies.obj2model.values())[which_obj],
                    which_obj=which_obj,
                    args=args,
                )
                train_loader, val_loader = utils.get_dataloader(
                    X,
                    y0,
                    val_ratio=(1 - args.proxies_val_ratio),
                    batch_size=args.proxies_batch_size,
                )
                trainer.launch(train_loader, val_loader)
            # train_flow_matching, with the validation rows of this repository
            set_seed(args.seed)
            flow_rows = data_size - validation_row_count(data_size, 0.25)
            upstream_loader = DataLoader(
                utils.DesignDataset(X[:flow_rows]),
                batch_size=args.fm_batch_size,
                shuffle=True,
            )
            pass_batches = iter(())

            def next_batch():
                nonlocal pass_batches
                try:
                    return next(pass_batches)
                except StopIteration:
                    pass_batches = iter(upstream_loader)
                    return next(pass_batches)

            class Epoch:
                def __len__(self):
                    return steps

                def __iter__(self):
                    for _ in range(steps):
                        yield next_batch()

            training_loader = Epoch()
            val_loader = DataLoader(
                utils.DesignDataset(X[flow_rows:]),
                batch_size=args.fm_batch_size,
                shuffle=False,
            )
            net = nets.VectorFieldNet(n_dim, args.fm_hidden_size)
            flow = nets.FlowMatching(
                net, args.fm_sigma, n_dim, args.fm_sampling_steps,
                prob_path=args.fm_prob_path,
            )
            optimizer = torch.optim.Adam(
                [p for p in flow.parameters() if p.requires_grad], lr=args.fm_lr
            )
            nll_val = utils.training(
                name=os.path.join(store, "reference"),
                max_patience=args.fm_patience,
                num_epochs=args.fm_epochs,
                model=flow,
                optimizer=optimizer,
                training_loader=training_loader,
                val_loader=val_loader,
            )
            # sampling: the saved flow model and the saved proxies
            flow_best = torch.load(
                os.path.join(store, "reference") + ".model", weights_only=False
            )
            classifiers = []
            for which_obj in range(n_obj):
                classifier = utils.SingleModel(
                    input_size=n_dim,
                    which_obj=which_obj,
                    hidden_size=args.hidden_size,
                    save_dir=store,
                    save_prefix="MultipleModels-Vallina",
                )
                classifier.load()
                classifiers.append(classifier)

        self.assertEqual(model.training_steps, len(nll_val) * steps)
        np.testing.assert_array_equal(model.validation_loss_history, nll_val)
        for ours, reference in zip(
            model.flow.state_dict().values(), flow_best.state_dict().values()
        ):
            self.assertTrue(torch.equal(ours, reference))
        for ours, reference in zip(model.proxy.models, classifiers):
            for a, b in zip(ours.state_dict().values(), reference.state_dict().values()):
                self.assertTrue(torch.equal(a, b))

    def test_an_epoch_has_the_optimizer_steps_of_an_upstream_epoch(self):
        import yaml
        from pathlib import Path
        from torch.utils.data import DataLoader

        upstream = upstream_modules("cpu")
        config_path = Path(__file__).resolve().parents[1] / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["paretoflow"]
        # Row counts of the official training pools in this benchmark.
        for official_rows in (60000, 48000, 45000, 42048, 12084):
            # Upstream ``train_flow_matching``: the dataset without its last
            # ``fm_validation_size`` rows, in a shuffled loader.
            training_rows = np.zeros((official_rows - 1000, 1), dtype=np.float32)
            upstream_loader = DataLoader(
                upstream.utils.DesignDataset(training_rows),
                batch_size=128,
                shuffle=True,
            )
            self.assertEqual(
                upstream_steps_per_epoch(official_rows, config), len(upstream_loader)
            )
        self.assertEqual(upstream_steps_per_epoch(60000, config), 461)
        with self.assertRaises(ValueError):
            upstream_steps_per_epoch(1000, config)

    def test_fixed_step_loader_continues_the_passes_over_the_rows(self):
        import torch
        from torch.utils.data import DataLoader

        rows = torch.arange(18, dtype=torch.float32).reshape(-1, 1)
        torch.manual_seed(3)
        loader = FixedStepLoader(DataLoader(rows, batch_size=8, shuffle=True), 5)
        self.assertEqual(len(loader), 5)
        epochs = [list(loader) for _ in range(3)]
        self.assertEqual([len(epoch) for epoch in epochs], [5, 5, 5])
        # A pass over 18 rows is three batches of 8, 8 and 2 rows; the fifteen
        # batches of the three epochs are five passes.
        batches = [batch for epoch in epochs for batch in epoch]
        self.assertEqual([len(batch) for batch in batches], [8, 8, 2] * 5)
        for start in range(0, 15, 3):
            one_pass = torch.cat(batches[start:start + 3]).reshape(-1)
            self.assertEqual(sorted(one_pass.tolist()), list(range(18)))
        self.assertFalse(
            torch.equal(torch.cat(batches[:3]), torch.cat(batches[3:6]))
        )
        with self.assertRaises(ValueError):
            FixedStepLoader(DataLoader(rows, batch_size=8), 0)

    def test_flow_validation_rows_scale_with_the_offline_dataset(self):
        self.assertEqual(
            [validation_row_count(n, 0.1) for n in (50, 100, 200, 400, 1000)],
            [5, 10, 20, 40, 100],
        )
        self.assertEqual(validation_row_count(5, 0.1), 1)
        with self.assertRaises(ValueError):
            validation_row_count(1, 0.1)

    def test_the_fit_size_is_the_training_split_of_the_proxies(self):
        import torch

        from experiments.generative_baseline.paretoflow import (
            proxy_training_rows, upstream_modules,
        )

        utils = upstream_modules("cpu").utils
        for rows in (18, 50, 75, 110, 200, 1000):
            for held_out in (0.1, 0.25):
                # The split that upstream ``train_proxies`` makes.
                train_loader, val_loader = utils.get_dataloader(
                    np.zeros((rows, 3)), np.zeros((rows, 1)),
                    val_ratio=1 - held_out, batch_size=8,
                )
                expected = len(train_loader.dataset)
                self.assertEqual(expected + len(val_loader.dataset), rows)
                self.assertEqual(
                    proxy_training_rows(rows, {"proxies_val_ratio": held_out}), expected
                )
        self.assertEqual(proxy_training_rows(50, {"proxies_val_ratio": 0.1}), 45)
        self.assertTrue(torch.is_tensor(train_loader.dataset[0][0]))

    def test_paretoflow_rows_record_the_training_split_not_n(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from experiments.generative_baseline import core

        # Neither the proxies nor the flow model are fitted on all 24 rows.
        rows_total = len(self.data["X_train"])
        model = fit_paretoflow(self.data, paretoflow_config(), self.proxy, 1, "cpu", OFFICIAL_ROWS)
        self.assertEqual((rows_total, model.fit_size), (24, 18))
        evaluation = {
            "candidates": np.zeros((4, 3)), "real_y": np.zeros((4, 2)), "surrogate_y": np.zeros((4, 2)),
            "MSEsur_real": 0.0, "HVreal": 1.0, "HVreal_75th": 1.0, "HVreal_50th": 1.0,
            "objective_min": np.zeros(2), "objective_max": np.ones(2), "normalized_ref": np.ones(2),
        }
        data = dict(self.data, offline_indices=np.arange(rows_total))
        for method, fitted, expected in (
            ("ParetoFlow", model, 18),
            # PCD is fitted on all rows.
            ("PCD", SimpleNamespace(), 24),
        ):
            with (
                self.subTest(method=method),
                tempfile.TemporaryDirectory() as directory,
                patch.object(core, "load_data", return_value=(self.task, data)),
                patch.object(core, "_fit", return_value=fitted),
                patch.object(core, "_proxy_mse", return_value=0.5),
                patch.object(core, "_generate", return_value=(np.zeros((4, 3)), None)),
                patch.object(core, "evaluate_candidates", return_value=evaluation),
            ):
                rows = core.run_group(
                    method=method, problem="zdt1", training_size=rows_total, offline_seed=1,
                    opt_seeds=[1], all_training_sizes=(rows_total,),
                    subset_cache_dir=Path(directory), output_dir=Path(directory),
                    output_size=4, n_gen=100, method_config={}, proxy_config={},
                    device_name="cpu",
                    completed=set(),
                )
                self.assertEqual(rows[0]["status"], "success", rows[0]["error_message"])
                self.assertEqual(rows[0]["submitted_solution_count"], 4)
                self.assertEqual(rows[0]["fit_size"], expected)
                self.assertEqual(rows[0]["training_size"], rows_total)

    def test_paretoflow_may_submit_fewer_designs_than_requested(self):
        """The user's decision of 2026-12-28: a short ParetoFlow set is scored as it is."""

        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from experiments.generative_baseline import core

        self.assertEqual(core.MAY_SUBMIT_FEWER, ("ParetoFlow",))
        for count in (1, 3, 4):
            core.check_candidate_count("ParetoFlow", np.zeros((count, 3)), 4)
        for candidates in (np.zeros((0, 3)), np.zeros((5, 3)), np.zeros(4)):
            with self.assertRaisesRegex(ValueError, "1 to 4"):
                core.check_candidate_count("ParetoFlow", candidates, 4)
        core.check_candidate_count("PCD", np.zeros((4, 3)), 4)
        with self.assertRaisesRegex(ValueError, "exactly 4"):
            core.check_candidate_count("PCD", np.zeros((3, 3)), 4)

        rows_total = len(self.data["X_train"])
        evaluation = {
            "candidates": np.zeros((3, 3)), "real_y": np.zeros((3, 2)), "surrogate_y": np.zeros((3, 2)),
            "MSEsur_real": 0.0, "HVreal": 1.0, "HVreal_75th": 1.0, "HVreal_50th": 1.0,
            "objective_min": np.zeros(2), "objective_max": np.ones(2), "normalized_ref": np.ones(2),
        }
        data = dict(self.data, offline_indices=np.arange(rows_total))
        for method, status in (("ParetoFlow", "success"), ("PCD", "failed")):
            with (
                self.subTest(method=method),
                tempfile.TemporaryDirectory() as directory,
                patch.object(core, "load_data", return_value=(self.task, data)),
                patch.object(core, "_fit", return_value=SimpleNamespace()),
                patch.object(core, "_proxy_mse", return_value=0.5),
                # Three designs where four were requested.
                patch.object(core, "_generate", return_value=(np.zeros((3, 3)), None)),
                patch.object(core, "evaluate_candidates", return_value=evaluation),
            ):
                row = core.run_group(
                    method=method, problem="zdt1", training_size=rows_total, offline_seed=1,
                    opt_seeds=[1], all_training_sizes=(rows_total,),
                    subset_cache_dir=Path(directory), output_dir=Path(directory),
                    output_size=4, n_gen=100, method_config={}, proxy_config={},
                    device_name="cpu", completed=set(),
                )[0]
                self.assertEqual(row["status"], status, row["error_message"])
                if status == "success":
                    self.assertEqual(
                        (row["configured_output_size"], row["submitted_solution_count"],
                         row["number_of_feasible_solutions"]),
                        (4, 3, 3),
                    )
                else:
                    self.assertIn("exactly 4", row["error_message"])

    def test_sampler_clips_on_every_continuous_task(self):
        """Upstream commit 64773b5: ``paretoflow_sample`` also repairs the
        bounds when ``task.is_continuous``."""

        from unittest.mock import patch

        config = paretoflow_config()
        model = fit_paretoflow(self.data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS)
        nets = upstream_modules("cpu").nets
        pinned_name = nets.DTLZ
        # The toy problem is neither a DTLZ nor a SyntheticProblem.
        self.assertNotIsInstance(self.task.problem, (nets.DTLZ, nets.SyntheticProblem))

        def repairs(task, **changes):
            repair = nets.FlowMatching.repair_boundary
            with patch.object(
                nets.FlowMatching, "repair_boundary", autospec=True, side_effect=repair
            ) as spy:
                generate_paretoflow(
                    model, self.data, paretoflow_config(**changes), 2, 4, task
                )
            return spy.call_count

        self.assertGreater(repairs(self.task), 0)
        self.assertEqual(repairs(self.task, clip_every_continuous_task=False), 0)
        # A discrete task is not clipped inside the sampler.
        proxy = SimpleNamespace(x_scaler=None, y_scaler=None, device="cpu")
        discrete = SimpleNamespace(problem=SimpleNamespace(
            name="c10mop1", xl=np.zeros(3), xu=np.ones(3)
        ))
        self.assertTrue(_OfficialPoolTaskAdapter(self.task, self.data, proxy).is_continuous)
        self.assertFalse(_OfficialPoolTaskAdapter(discrete, self.data, proxy).is_continuous)
        self.assertFalse(
            _OfficialPoolTaskAdapter(self.task, self.data, proxy, False).is_continuous
        )
        # The upstream name is back in place after every call.
        self.assertIs(nets.DTLZ, pinned_name)

    def test_sampler_bridge_swaps_the_problem_test_only_for_continuous_tasks(self):
        nets = upstream_modules("cpu").nets
        pinned_name = nets.DTLZ
        problem = self.task.problem
        with sampler_clips_continuous_task(nets, SimpleNamespace(is_continuous=False)):
            self.assertIs(nets.DTLZ, pinned_name)
            self.assertNotIsInstance(problem, nets.DTLZ)
        with self.assertRaises(RuntimeError):
            with sampler_clips_continuous_task(nets, SimpleNamespace(is_continuous=True)):
                self.assertIsInstance(problem, nets.DTLZ)
                raise RuntimeError("stop")
        self.assertIs(nets.DTLZ, pinned_name)

    def test_start_designs_follow_the_upstream_selection_and_repeat_small_data(self):
        from src.off_moo_selection import get_N_nondominated_index

        proxy = SimpleNamespace(x_scaler=None, y_scaler=None, device="cpu")
        adapter = _OfficialPoolTaskAdapter(self.task, self.data, proxy)
        y = self.data["y_train"]
        x_10, y_10 = adapter.get_N_non_dominated_solutions(N=10)
        expected = get_N_nondominated_index(y, 10)
        np.testing.assert_array_equal(y_10, y[expected])
        np.testing.assert_array_equal(x_10, self.data["X_train"][expected])
        x_60, _ = adapter.get_N_non_dominated_solutions(N=60)
        self.assertEqual(len(x_60), 60)
        self.assertEqual(len(np.unique(x_60, axis=0)), len(y))

    def test_start_scores_follow_the_direction_of_the_offspring(self):
        """Upstream's start design of a weight vector is the offline row with
        the largest weighted sum of the standardized objectives: the worst row
        of a minimized task, with a score of the opposite sign to the scores
        of the offspring.  The default hands upstream the negated values."""

        import torch

        from experiments.DL_MOBO_baseline.official_neural import upstream_z_score
        from src.off_moo_selection import get_N_nondominated_index

        nets = upstream_modules("cpu").nets
        x, y = self.data["X_train"], self.data["y_train"]
        proxy = SimpleNamespace(
            x_scaler=upstream_z_score(x), y_scaler=upstream_z_score(y), device="cpu"
        )
        z = proxy.y_scaler.transform(y)
        # The rows that the sampler starts from, and their second objective.
        rows = np.asarray(get_N_nondominated_index(y, 3), dtype=int)
        second = z[rows, 1]
        weights = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
        for keep_upstream, sign, pick in ((False, -1.0, np.argmin), (True, 1.0, np.argmax)):
            with self.subTest(keep_upstream=keep_upstream):
                adapter = _OfficialPoolTaskAdapter(
                    self.task, self.data, proxy, keep_upstream_initial_scores=keep_upstream
                )
                np.testing.assert_array_equal(adapter.normalize_y(y), sign * z)
                # The min-max values of the printed hypervolume keep their sign.
                np.testing.assert_allclose(
                    adapter.normalize_y(y, normalization_method="min-max"),
                    (y - y.min(axis=0)) / (y.max(axis=0) - y.min(axis=0)),
                )
                start = nets.FlowMatching.initialize_pareto_set(
                    SimpleNamespace(D=3), 3, objectives_weights=weights, task=adapter,
                    methods="d_best",
                )
                # Weight (0, 1): the row with the smallest second objective by
                # default, the row with the largest one as upstream.
                design, score = start[0]
                chosen = int(pick(second))
                np.testing.assert_allclose(
                    design.numpy(), proxy.x_scaler.transform(x[rows])[chosen]
                )
                self.assertAlmostEqual(float(score), sign * second[chosen])
        # The default score is the negated objective, as the score of an
        # offspring is the negated prediction: the best row has the largest.
        self.assertEqual(-second.min(), (-second).max())

    def test_one_remaining_design_is_selected_and_scored(self):
        """When the duplicates of the archive leave one design, upstream's
        selection squeezes the row dimension away and its sorting fails, in
        the sampler and in the final selection."""

        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from experiments.generative_baseline import core
        from experiments.generative_baseline.paretoflow import selection_keeps_single_design

        nets = upstream_modules("cpu").nets
        config = paretoflow_config()
        model = fit_paretoflow(self.data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS)
        classifiers = list(model.proxy.models)
        name = "get_N_non_dominated_solutions"
        pinned = vars(nets.FlowMatching)[name]
        one, two = np.full((1, 3), 0.5), np.array([[0.2, 0.5, 0.5], [0.8, 0.5, 0.5]])
        with self.assertRaises(Exception):
            nets.FlowMatching.get_N_non_dominated_solutions(one, np.zeros((1, 2)), 4, classifiers)
        expected, _ = nets.FlowMatching.get_N_non_dominated_solutions(
            two, np.zeros((2, 2)), 4, classifiers
        )
        with selection_keeps_single_design(nets):
            kept, _ = nets.FlowMatching.get_N_non_dominated_solutions(
                one, np.zeros((1, 2)), 4, classifiers
            )
            np.testing.assert_array_equal(kept, one)
            # Two or more rows: the upstream function.
            several, _ = nets.FlowMatching.get_N_non_dominated_solutions(
                two, np.zeros((2, 2)), 4, classifiers
            )
            np.testing.assert_array_equal(several, expected)
        self.assertIs(vars(nets.FlowMatching)[name], pinned)

        first_row_only = staticmethod(lambda pareto_set: [pareto_set[0].float()])
        for keep_upstream in (False, True):
            with self.subTest(keep_upstream_selection=keep_upstream), patch.object(
                nets.FlowMatching, "remove_duplicates", first_row_only
            ):
                settings = paretoflow_config(keep_upstream_selection=keep_upstream)
                designs, predicted = generate_paretoflow(
                    model, self.data, settings, 2, 4, self.task
                )
                self.assertEqual((designs.shape, predicted.shape), ((1, 3), (1, 2)))
                self.assertTrue(np.all(np.isfinite(designs)))
            self.assertIs(vars(nets.FlowMatching)[name], pinned)

        # The run: one design is submitted, evaluated and scored.
        rows_total = len(self.data["X_train"])
        everything = np.vstack((self.data["y_train"], self.data["y_test"]))
        data = dict(
            self.data, offline_indices=np.arange(rows_total),
            metric_reference_values=everything,
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(core, "load_data", return_value=(self.task, data)),
            patch.object(core, "_fit", return_value=model),
            patch.object(core, "_proxy_mse", return_value=0.5),
            patch.object(nets.FlowMatching, "remove_duplicates", first_row_only),
        ):
            row = core.run_group(
                method="ParetoFlow", problem="zdt1", training_size=rows_total,
                offline_seed=1, opt_seeds=[2], all_training_sizes=(rows_total,),
                subset_cache_dir=Path(directory), output_dir=Path(directory),
                output_size=4, n_gen=100, method_config=config, proxy_config=self.proxy,
                device_name="cpu", completed=set(),
            )[0]
        self.assertEqual(row["status"], "success", row["error_message"])
        self.assertEqual(
            (row["configured_output_size"], row["submitted_solution_count"],
             row["number_of_feasible_solutions"]),
            (4, 1, 1),
        )
        self.assertTrue(np.isfinite([row["HVreal"], row["HVreal_75th"], row["HVreal_50th"]]).all())

    def test_selection_removes_duplicates_and_ranks_minimized_predictions(self):
        import torch

        from experiments.DL_MOBO_baseline.core import Predictor, Standardizer

        class Column(torch.nn.Module):
            def __init__(self, index, sign):
                super().__init__()
                self.index, self.sign = index, sign
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return self.sign * x[:, self.index:self.index + 1]

        # Objective 1 is x0 and objective 2 is 1 - x0 (shifted): every design
        # is non-dominated except those that a third coordinate makes worse.
        class Shifted(Column):
            def forward(self, x):
                return 1.0 - x[:, :1] + x[:, 1:2]

        identity = Standardizer(mean=np.zeros(2), scale=np.ones(2))
        x_scaler = Standardizer(mean=np.array([10.0, 0.0]), scale=np.array([2.0, 1.0]))

        class First(Column):
            def forward(self, x):
                return x[:, :1] + x[:, 1:2]

        proxy = Predictor(
            models=(First(0, 1.0), Shifted(0, 1.0)),
            x_scaler=x_scaler,
            y_scaler=identity,
            device=torch.device("cpu"),
            joint=False,
        )
        upstream = upstream_modules("cpu")
        # Standardized archive: three good designs, one duplicate of the first
        # and two designs that the second coordinate makes dominated.
        archive = np.array(
            [[0.1, 0.0], [0.5, 0.0], [0.9, 0.0], [0.1, 0.0], [0.5, 0.4], [0.9, 0.8]],
            dtype=np.float32,
        )
        selected = select_solutions(upstream, archive, proxy, 3, False)
        expected = x_scaler.inverse(archive[:3].astype(float))
        np.testing.assert_allclose(
            selected[np.argsort(selected[:, 0])], expected, atol=1e-6
        )
        # More requested than unique designs: the five unique designs remain,
        # with either selection.
        self.assertEqual(len(select_solutions(upstream, archive, proxy, 10, False)), 5)
        self.assertEqual(len(select_solutions(upstream, archive, proxy, 10, True)), 5)

        # keep_upstream_selection calls the upstream function as it is, with
        # the index function of upstream main.
        from src.off_moo_selection import get_N_nondominated_index, get_N_nondominated_indices

        unique = x_scaler.inverse(archive[[0, 1, 2, 4, 5]].astype(float))
        pinned = upstream.nets.get_N_nondominated_indices
        with selection_indices_of_upstream_main(upstream.nets):
            self.assertIs(upstream.nets.get_N_nondominated_indices, get_N_nondominated_indices)
            reference, _ = upstream.nets.FlowMatching.get_N_non_dominated_solutions(
                unique, np.zeros((5, 2)), 3, list(proxy.models)
            )
        self.assertIs(upstream.nets.get_N_nondominated_indices, pinned)
        selected = select_solutions(upstream, archive, proxy, 3, True)
        np.testing.assert_array_equal(selected, reference)
        self.assertIs(upstream.nets.get_N_nondominated_indices, pinned)
        # Upstream's inputs: the proxies see the denormalized designs, and the
        # negated predictions are ranked as minimized objectives.
        with torch.no_grad():
            negated = np.column_stack([
                -model(torch.as_tensor(unique, dtype=torch.float32)).numpy().ravel()
                for model in proxy.models
            ])
        rows = get_N_nondominated_index(negated, 3)
        np.testing.assert_array_equal(
            selected[np.lexsort(selected.T)], unique[rows][np.lexsort(unique[rows].T)]
        )

    @staticmethod
    def category_task(classes=(3, 3, 3)):
        """A task of categorical designs with upstream's logits functions."""

        from experiments.DL_MOBO_baseline.test_search_space import _discrete_dataset

        dataset = _discrete_dataset(classes)
        upper = np.asarray(classes, dtype=float) - 1.0
        return SimpleNamespace(
            problem=SimpleNamespace(
                name="c10mop1", n_var=len(classes), xl=np.zeros(len(classes)), xu=upper
            ),
            is_discrete=True, dataset=dataset,
            to_logits=dataset.to_logits, to_integers=dataset.to_integers,
        )

    @staticmethod
    def category_data():
        every = np.array(
            [[a, b, c] for a in range(3) for b in range(3) for c in range(3)], dtype=float
        )
        x = every[np.random.default_rng(5).permutation(len(every))]
        y = np.column_stack((x[:, 0] + 0.1 * x[:, 2], (2.0 - x[:, 0]) + 0.1 * x[:, 1]))
        return {"X_train": x[:22], "y_train": y[:22], "X_test": x[22:], "y_test": y[22:]}

    def test_category_designs_are_encoded_as_logits(self):
        """Upstream trains ParetoFlow on ``to_logits`` of a discrete task; its
        statements unpack three sizes from the two-dimensional result."""

        task, data = self.category_task(), self.category_data()
        config = paretoflow_config()
        x = data["X_train"]

        logits = task.to_logits(x.astype(np.int64))
        self.assertEqual(logits.shape, (len(x), 9))
        with self.assertRaises(ValueError):
            _, _, _ = tuple(logits.shape)  # paretoflow_experiments.py

        encode_x = design_encoder(task, config)
        np.testing.assert_array_equal(encode_x(x), logits)
        # The switch, a continuous task and a permutation task: no encoder.
        self.assertIsNone(design_encoder(task, paretoflow_config(logits_on_category_tasks=False)))
        self.assertIsNone(design_encoder(self.task, config))
        self.assertIsNone(design_encoder(None, config))
        permutation = SimpleNamespace(problem=SimpleNamespace(name="bitsp20"), is_discrete=False)
        self.assertIsNone(design_encoder(permutation, config))

        model = fit_paretoflow(data, config, self.proxy, 1, "cpu", OFFICIAL_ROWS, task=task)
        self.assertEqual(model.flow.D, 9)
        np.testing.assert_allclose(model.proxy.x_scaler.mean, logits.mean(axis=0))
        # Predictions take designs, not logits.
        self.assertEqual(model.proxy.predict(data["X_test"]).shape, (5, 2))

        # The sampler starts from the logits of the offline designs.
        adapter = _OfficialPoolTaskAdapter(task, data, model.proxy)
        self.assertFalse(adapter.is_continuous)
        self.assertFalse(adapter.is_discrete or adapter.is_sequence)
        start_x, start_y = adapter.get_N_non_dominated_solutions(N=5)
        self.assertEqual(start_x.shape, (5, 9))
        from src.off_moo_selection import get_N_nondominated_index

        rows = get_N_nondominated_index(data["y_train"], 5)
        np.testing.assert_array_equal(start_x, logits[rows])
        np.testing.assert_array_equal(start_y, data["y_train"][rows])
        self.assertEqual(adapter.denormalize_x(np.zeros(18)).shape, (2, 9))

        # Sampled logits are decoded position by position, inside the bounds.
        from experiments.DL_MOBO_baseline.core import aligned_to_integers

        decode = design_decoder(task, model.proxy)
        sampled = np.random.default_rng(6).normal(size=(40, 9))
        np.testing.assert_array_equal(
            decode(sampled),
            aligned_to_integers(task.dataset, sampled, task.problem.xl, task.problem.xu),
        )
        np.testing.assert_array_equal(decode(logits), x)
        self.assertFalse(
            np.array_equal(decode(sampled), np.asarray(task.to_integers(sampled)))
        )

        for keep_upstream in (False, True):
            with self.subTest(keep_upstream_selection=keep_upstream):
                settings = paretoflow_config(keep_upstream_selection=keep_upstream)
                designs, predicted = generate_paretoflow(model, data, settings, 2, 4, task)
                self.assertEqual(designs.shape[1], 3)
                self.assertTrue(1 <= len(designs) <= 4)
                self.assertEqual(predicted.shape, (len(designs), 2))
                np.testing.assert_array_equal(designs, np.rint(designs))
                self.assertTrue(np.all((designs >= 0) & (designs <= 2)))
                # No design is submitted twice.
                self.assertEqual(len(np.unique(designs, axis=0)), len(designs))

        # The switch: the models take the three integers of a design.
        settings = paretoflow_config(logits_on_category_tasks=False)
        numeric = fit_paretoflow(data, settings, self.proxy, 1, "cpu", OFFICIAL_ROWS, task=task)
        self.assertEqual(numeric.flow.D, 3)
        self.assertIsNone(numeric.proxy.encode_x)
        designs, _ = generate_paretoflow(numeric, data, settings, 2, 4, task)
        np.testing.assert_array_equal(designs, np.rint(designs))
        self.assertEqual(len(np.unique(designs, axis=0)), len(designs))

    def test_decoded_designs_are_selected_without_repeats(self):
        """Rows that differ before the decoding decode to one design.  It is
        kept once, and the proxies rank the decoded designs."""

        import torch

        from experiments.DL_MOBO_baseline.core import Predictor, Standardizer

        class First(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return x[:, :1] + x[:, 1:2]

        class Second(First):
            def forward(self, x):
                return 1.0 - x[:, :1] + x[:, 1:2]

        identity = Standardizer(mean=np.zeros(2), scale=np.ones(2))
        proxy = Predictor(
            models=(First(), Second()), x_scaler=identity, y_scaler=identity,
            device=torch.device("cpu"), joint=False,
        )
        upstream = upstream_modules("cpu")
        archive = np.array(
            [[0.1, 0.0], [0.9, 0.0], [0.2, 0.0], [1.1, 0.0], [0.4, 1.0], [2.0, 0.0]],
            dtype=np.float32,
        )

        def decode(rows):
            return np.rint(rows).astype(np.int64)

        np.testing.assert_array_equal(first_occurrences(decode(archive)), [0, 1, 4, 5])
        unique = np.array([[0, 0], [1, 0], [0, 1], [2, 0]])
        # (0, 1) is dominated by (0, 0): the three other designs are kept.
        selected = select_solutions(upstream, archive, proxy, 3, False, decode=decode)
        np.testing.assert_array_equal(
            selected[np.lexsort(selected.T[::-1])], [[0, 0], [1, 0], [2, 0]]
        )
        for keep_upstream in (False, True):
            with self.subTest(keep_upstream_selection=keep_upstream):
                # More requested than designs: the four designs, once each.
                everything = select_solutions(
                    upstream, archive, proxy, 10, keep_upstream, decode=decode
                )
                np.testing.assert_array_equal(
                    everything[np.lexsort(everything.T[::-1])],
                    unique[np.lexsort(unique.T[::-1])],
                )
                some = select_solutions(
                    upstream, archive, proxy, 2, keep_upstream, decode=decode
                )
                self.assertEqual(len(np.unique(some, axis=0)), 2)
        # Without the decoding the six rows are kept and returned as they
        # are; decoded afterwards they hold two designs twice.
        rows = select_solutions(upstream, archive, proxy, 10, False)
        self.assertEqual(rows.shape, (6, 2))
        self.assertEqual(len(np.unique(decode(rows), axis=0)), 4)

    def test_paretoflow_settings_change_the_configuration_hash(self):
        old = {"algorithm": {"train_steps": 10000}, "proxy": {"epochs": 200}}
        new = {"algorithm": paretoflow_config(), "proxy": dict(self.proxy)}
        self.assertNotEqual(
            configuration_hash("ParetoFlow", old),
            configuration_hash("ParetoFlow", new),
        )
        self.assertNotEqual(
            configuration_hash("ParetoFlow", new),
            configuration_hash(
                "ParetoFlow",
                {
                    "algorithm": paretoflow_config(keep_upstream_selection=True),
                    "proxy": dict(self.proxy),
                },
            ),
        )


if __name__ == "__main__":
    unittest.main()
