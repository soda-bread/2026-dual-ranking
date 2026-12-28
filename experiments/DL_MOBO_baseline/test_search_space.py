"""The search space and the Vallina training follow the Off-MOO-Bench code."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from experiments.DL_MOBO_baseline.core import (
    SearchSpace,
    aligned_to_integers,
    ensure_import_paths,
    load_config,
    official_search_space,
    optimize_neural,
    set_seed,
)
from experiments.DL_MOBO_baseline.official_neural import (
    fit_official_predictor,
    upstream_modules,
    upstream_z_score,
)

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


def _discrete_dataset(classes):
    """An upstream ``DiscreteDataset`` that only knows its class counts."""

    ensure_import_paths()
    from off_moo_bench.datasets.discrete_dataset import DiscreteDataset

    dataset = object.__new__(DiscreteDataset)
    dataset.num_classes_on_each_position = list(classes)
    return dataset


class LogitDecodingTests(unittest.TestCase):
    def test_aligned_decoding_inverts_upstream_to_logits(self):
        classes = [2, 3, 2, 4, 5]
        dataset = _discrete_dataset(classes)
        rng = np.random.default_rng(0)
        designs = np.column_stack([rng.integers(0, k, size=200) for k in classes])
        logits = dataset.to_logits(designs)
        # to_logits writes k columns for a position with k classes.
        self.assertEqual(logits.shape, (200, sum(classes)))

        np.testing.assert_array_equal(aligned_to_integers(dataset, logits), designs)
        # Upstream to_integers reads k - 1 columns per position, so it reads
        # columns that belong to other positions.
        upstream = np.asarray(dataset.to_integers(logits))
        self.assertLess(np.mean(np.all(upstream == designs, axis=1)), 0.5)

    def test_positions_whose_values_start_at_one_keep_their_largest_value(self):
        # IN1K/MOP1 to 3, 7 and 8 have positions with the values 1 to k.
        classes, lower, upper = [3, 3, 2], np.array([1, 0, 1]), np.array([3, 2, 2])
        dataset = _discrete_dataset(classes)
        designs = np.array([
            [a, b, c] for a in (1, 2, 3) for b in (0, 1, 2) for c in (1, 2)
        ])
        logits = dataset.to_logits(designs)
        np.testing.assert_array_equal(
            aligned_to_integers(dataset, logits, lower, upper), designs
        )
        # Without the bounds the values are taken to start at 0, which turns
        # the largest value of such a position into the one below it.
        assumed = aligned_to_integers(dataset, logits)
        np.testing.assert_array_equal(assumed[:, 1], designs[:, 1])
        np.testing.assert_array_equal(assumed[:, 0], np.minimum(designs[:, 0], 2))
        # No design holds the value 0 there; the nearest value is returned.
        decoded = aligned_to_integers(dataset, np.full((1, sum(classes)), -1.0), lower, upper)
        np.testing.assert_array_equal(decoded, [[1, 0, 1]])
        random = aligned_to_integers(
            dataset, np.random.default_rng(2).normal(size=(300, sum(classes))), lower, upper
        )
        self.assertTrue(np.all(random >= lower) and np.all(random <= upper))

    def test_aligned_decoding_rejects_a_wrong_number_of_columns(self):
        dataset = _discrete_dataset([2, 3])
        with self.assertRaises(ValueError):
            aligned_to_integers(dataset, np.zeros((4, 4)))

    def test_decoded_values_stay_inside_the_classes(self):
        classes = [2, 3, 4]
        dataset = _discrete_dataset(classes)
        rng = np.random.default_rng(1)
        decoded = aligned_to_integers(dataset, rng.normal(size=(500, sum(classes))))
        self.assertTrue(np.all(decoded >= 0))
        self.assertTrue(np.all(decoded.max(axis=0) <= np.array(classes) - 1))


class SearchSpaceTests(unittest.TestCase):
    def test_box_is_the_bounds_of_the_official_problem(self):
        task = SimpleNamespace(
            problem=SimpleNamespace(
                xl=np.array([0.0, -5.0, 2.0]), xu=np.array([4.0, 15.0, 2.0])
            ),
            x=np.array([[1.0, 5.0, 2.0], [2.0, 6.0, 2.0]]),
            x_test=np.array([[0.5, 5.5, 2.0], [1.5, 9.0, 2.0]]),
        )
        space = official_search_space("zdt1", task)
        np.testing.assert_allclose(space.lower, [0.0, -5.0, 2.0])
        # A constant column keeps a span of one instead of dividing by zero.
        np.testing.assert_allclose(space.span, [4.0, 20.0, 1.0])
        self.assertIsNone(space.decode)

        # Upstream: the envelope of the training and the test pool.
        upstream = official_search_space(
            "zdt1", task, keep_upstream_dataset_bounds=True
        )
        np.testing.assert_allclose(upstream.lower, [0.5, 5.0, 2.0])
        np.testing.assert_allclose(upstream.span, [1.5, 4.0, 1.0])

    def test_permutations_are_searched_as_they_are(self):
        space = official_search_space("bitsp20", SimpleNamespace())
        self.assertEqual(
            (space.lower, space.span, space.decode, space.model_inputs),
            (None, None, None, None),
        )
        # Upstream's inputs take their statistics from the offline designs.
        with self.assertRaisesRegex(ValueError, "offline designs"):
            official_search_space(
                "bitsp20", SimpleNamespace(), keep_upstream_permutation_inputs=True
            )

    def test_permutation_search_scores_the_inputs_of_the_upstream_surrogate_problem(self):
        import torch
        from unittest.mock import patch

        from experiments.DL_MOBO_baseline import core
        from experiments.DL_MOBO_baseline.core import Predictor, Standardizer

        tkwargs = upstream_modules().data.tkwargs
        tkwargs["device"] = torch.device("cpu")
        from off_moo_baselines.end2end.surrogate_problem import End2EndSurrogateProblem
        from off_moo_baselines.multiple_models.surrogate_problem import (
            MultipleSurrogateProblem,
        )

        rng = np.random.default_rng(8)
        cities = 6

        def tours(count):
            # Tours start at city 0, so the first position is constant.
            return np.array([
                np.concatenate(([0], 1 + rng.permutation(cities - 1))) for _ in range(count)
            ])

        pool, test_pool = tours(40), tours(15)
        offline, y = pool[:12], rng.random((12, 2))
        # The statistics of upstream ``DatasetBuilder``: the envelope of the
        # two pools, and the z-score of the dataset that the method receives.
        both = np.vstack((pool, test_pool))
        x_min, x_max = both.min(axis=0), both.max(axis=0)
        mean = offline.mean(axis=0)
        deviation = np.sqrt(np.square(offline - mean).mean(axis=0))
        deviation = np.where(deviation == 0.0, 1.0, deviation)

        def denormalize_x(x, normalization_method):
            self.assertEqual(normalization_method, "min-max")
            return x * (x_max - x_min) + x_min

        problem = SimpleNamespace(
            name="bitsp20", n_var=cities, n_obj=2,
            xl=np.zeros(cities), xu=np.full(cities, cities - 1.0),
        )
        task = SimpleNamespace(
            problem=problem, x=pool, x_test=test_pool,
            denormalize_x=denormalize_x, normalize_x=lambda x: (x - mean) / deviation,
        )

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.layer = torch.nn.Linear(cities, 2)

            def set_kwargs(self, **kwargs):
                self.to(**kwargs)

            def forward(self, x):
                return self.layer(x)

        model = Model()
        identity = Standardizer(mean=np.zeros(cities), scale=np.ones(cities))
        predictor = Predictor(
            models=(model,), x_scaler=identity,
            y_scaler=Standardizer(mean=np.zeros(2), scale=np.ones(2)),
            device=torch.device("cpu"), joint=True,
        )

        def searched_problem(space):
            captured = {}

            def capture(problem, initial, *args, **kwargs):
                captured["problem"] = problem
                return initial, 0

            with patch.object(core, "_run_nsga2", capture):
                designs, _ = optimize_neural(predictor, task, offline, y, 3, 8, 5, space)
            # The search itself stays on permutations.
            self.assertTrue(all(sorted(row) == list(range(cities)) for row in designs))
            return captured["problem"]

        candidates = tours(9)
        space = official_search_space(
            "bitsp20", task, x_offline=offline, keep_upstream_permutation_inputs=True
        )
        self.assertEqual((space.lower, space.span, space.decode), (None, None, None))
        ours = searched_problem(space).evaluate(candidates, return_values_of=["F"])
        for upstream_class in (MultipleSurrogateProblem, End2EndSurrogateProblem):
            with self.subTest(upstream=upstream_class.__name__):
                theirs = upstream_class(
                    n_var=cities, n_obj=2, model=model, task=task
                ).evaluate(candidates, return_values_of=["F"])
                np.testing.assert_allclose(ours, theirs, rtol=1e-6)
        # ((x * (x_max - x_min) + x_min) - mean) / std: the first position is
        # constant, and the others hold the values 1 to 5.
        np.testing.assert_array_equal((x_min, x_max), ([0, 1, 1, 1, 1, 1], [0, 5, 5, 5, 5, 5]))
        np.testing.assert_allclose(
            space.model_inputs(candidates),
            (candidates * [0, 4, 4, 4, 4, 4] + [0, 1, 1, 1, 1, 1] - mean) / deviation,
        )
        # These are not the inputs that the model was trained on.
        as_trained = predictor.predict(candidates)
        self.assertFalse(np.allclose(ours, as_trained, atol=1e-3))
        plain = official_search_space(
            "bitsp20", task, x_offline=offline, keep_upstream_permutation_inputs=False
        )
        np.testing.assert_allclose(
            searched_problem(plain).evaluate(candidates, return_values_of=["F"]), as_trained
        )

    def test_logit_tasks_search_the_logits_of_the_designs_inside_the_bounds(self):
        classes = [2, 4]
        dataset = _discrete_dataset(classes)

        def encode_x(x):
            return dataset.to_logits(np.asarray(x, dtype=np.int64)).reshape(len(x), -1)

        # The pools never hold the last value of the second position.
        task = SimpleNamespace(
            problem=SimpleNamespace(xl=np.array([0.0, 0.0]), xu=np.array([1.0, 3.0])),
            x=np.array([[0, 0], [1, 2]]),
            x_test=np.array([[1, 1], [0, 2]]),
            dataset=dataset,
            to_integers=dataset.to_integers,
        )
        every_design = np.array([[a, b] for a in range(2) for b in range(4)])
        # The default decodes position by position, not with upstream's function.
        self.assertNotEqual(
            official_search_space("c10mop1", task, encode_x).decode, dataset.to_integers
        )
        space = official_search_space(
            "c10mop1", task, encode_x, keep_upstream_to_integers=False
        )
        logits = encode_x(every_design)
        np.testing.assert_allclose(space.lower, logits.min(axis=0))
        np.testing.assert_allclose(space.lower + space.span, logits.max(axis=0))
        np.testing.assert_array_equal(space.decode(encode_x(task.x)), task.x)

        upstream = official_search_space(
            "c10mop1", task, encode_x,
            keep_upstream_to_integers=True, keep_upstream_dataset_bounds=True,
        )
        pools = encode_x(np.vstack((task.x, task.x_test)))
        low, high = pools.min(axis=0), pools.max(axis=0)
        np.testing.assert_allclose(upstream.lower, low)
        np.testing.assert_allclose(upstream.span, np.where(high > low, high - low, 1.0))
        # The value that the pools never hold widens the box of the problem.
        self.assertTrue(np.all(space.lower <= low))
        self.assertTrue(np.all(space.lower + space.span >= high))
        self.assertTrue(np.any(space.lower + space.span > high))
        self.assertEqual(upstream.decode, dataset.to_integers)

    def test_logit_tasks_start_from_the_designs_of_every_other_method(self):
        """Fewer offline rows than members: the same fill-up designs, as logits."""

        from unittest.mock import patch

        from experiments.DL_MOBO_baseline import core
        from src.official_initialization import official_initial_population

        classes, lower, upper = [3, 3, 2, 4], [1, 0, 0, 0], [3, 2, 1, 3]
        dataset = _discrete_dataset(classes)

        def encode_x(x):
            return dataset.to_logits(np.asarray(x, dtype=np.int64)).reshape(len(x), -1)

        problem = SimpleNamespace(
            name="in1kmop1", n_var=4, n_obj=2,
            xl=np.array(lower, dtype=float), xu=np.array(upper, dtype=float),
        )
        rng = np.random.default_rng(3)
        x = np.column_stack([rng.integers(low, high + 1, size=6) for low, high in zip(lower, upper)])
        y = rng.random((6, 2))
        task = SimpleNamespace(
            problem=problem, dataset=dataset, to_integers=dataset.to_integers,
            x=x, x_test=x,
        )
        predictor = SimpleNamespace(search_rows=None, encode_x=encode_x)

        def initial_designs(space, seed):
            # The search is skipped: the returned designs are the decoded start.
            with patch.object(core, "_run_nsga2", lambda problem, initial, *a, **k: (initial, 0)):
                return optimize_neural(predictor, task, x, y, 3, 20, seed, space)[0]

        space = official_search_space(
            "in1kmop1", task, encode_x, keep_upstream_to_integers=False
        )
        self.assertTrue(space.fill_with_designs)
        shared = official_initial_population(problem, x, y, 20, 5)
        self.assertEqual(shared.shape, (20, 4))
        np.testing.assert_array_equal(initial_designs(space, 5), shared)
        self.assertFalse(np.array_equal(initial_designs(space, 6), shared))

        # Upstream's envelope keeps upstream's own fill-up, the lhs rows of
        # the cube, which decode to other designs.
        upstream = official_search_space(
            "in1kmop1", task, encode_x,
            keep_upstream_to_integers=False, keep_upstream_dataset_bounds=True,
        )
        self.assertFalse(upstream.fill_with_designs)
        with_lhs = initial_designs(upstream, 5)
        np.testing.assert_array_equal(with_lhs[:6], shared[:6])
        self.assertFalse(np.array_equal(with_lhs[6:], shared[6:]))
        # A continuous task has no decoding, and lhs rows of its cube are designs.
        self.assertFalse(official_search_space("zdt1", SimpleNamespace(
            problem=SimpleNamespace(xl=np.zeros(2), xu=np.ones(2)),
        )).fill_with_designs)

    def test_returned_designs_follow_the_shared_rule_unless_upstream_is_selected(self):
        from unittest.mock import patch

        from experiments.DL_MOBO_baseline import core
        from src.discrete_benchmark import project_discrete_decisions
        from src.official_initialization import official_initial_population
        from src.opt_problem import build_problem

        def returned(predictor, task, x, y, space):
            # The search is skipped: the returned designs are the start.
            with patch.object(core, "_run_nsga2", lambda problem, initial, *a, **k: (initial, 0)):
                return optimize_neural(predictor, task, x, y, 3, len(x), 1, space)[0]

        # The first position holds the values 1 to 3, as on IN-1K/MOP1.
        classes, lower, upper = [3, 3, 2], [1, 0, 0], [3, 2, 1]
        dataset = _discrete_dataset(classes)

        def encode_x(x):
            return dataset.to_logits(np.asarray(x, dtype=np.int64)).reshape(len(x), -1)

        problem = SimpleNamespace(
            name="in1kmop1", n_var=3, n_obj=2,
            xl=np.array(lower, dtype=float), xu=np.array(upper, dtype=float),
        )
        x = np.array([[a, b, c] for a in (1, 2, 3) for b in (0, 1, 2) for c in (0, 1)])
        y = np.random.default_rng(2).random((len(x), 2))
        task = SimpleNamespace(
            problem=problem, dataset=dataset, to_integers=dataset.to_integers,
            x=x, x_test=x,
        )
        predictor = SimpleNamespace(search_rows=None, encode_x=encode_x)
        start = official_initial_population(problem, x, y, len(x), 1)
        # The default: the designs that are returned are the designs whose
        # logits were searched.
        shared = official_search_space("in1kmop1", task, encode_x)
        self.assertFalse(shared.upstream_final_designs)
        np.testing.assert_array_equal(returned(predictor, task, x, y, shared), start)
        upstream = official_search_space(
            "in1kmop1", task, encode_x,
            keep_upstream_to_integers=True, keep_upstream_final_designs=True,
        )
        self.assertTrue(upstream.upstream_final_designs)
        decoded = np.asarray(dataset.to_integers(encode_x(start).astype(np.float32)))
        # Upstream's to_integers returns 0 where the designs hold 1 to 3.
        self.assertTrue(np.any(decoded[:, 0] < 1))
        np.testing.assert_array_equal(returned(predictor, task, x, y, upstream), decoded)
        moved = official_search_space(
            "in1kmop1", task, encode_x, keep_upstream_to_integers=True
        )
        self.assertFalse(moved.upstream_final_designs)
        np.testing.assert_array_equal(
            returned(predictor, task, x, y, moved),
            project_discrete_decisions(problem, decoded),
        )

        # MO-Portfolio: the returned designs are repaired.  Upstream repairs
        # the normalized designs during the search and evaluates the
        # denormalized ones as they are.
        portfolio = build_problem("mo-portfolio")
        x = 0.01 + 0.5 * np.random.default_rng(3).random((8, portfolio.n_var))
        y = np.random.default_rng(4).random((8, 2))
        task = SimpleNamespace(problem=portfolio, x=x, x_test=x)
        predictor = SimpleNamespace(search_rows=None, encode_x=None)
        kept = returned(predictor, task, x, y, official_search_space(
            "mo-portfolio", task, keep_upstream_final_designs=True
        ))
        self.assertEqual(kept.shape, x.shape)
        self.assertFalse(np.allclose(kept.sum(axis=1), 1.0))
        distance = np.abs(kept[:, None, :] - x[None, :, :]).max(axis=2).min(axis=1)
        np.testing.assert_allclose(distance, 0.0, atol=1e-12)
        repaired = returned(
            predictor, task, x, y, official_search_space("mo-portfolio", task)
        )
        np.testing.assert_allclose(repaired.sum(axis=1), 1.0)

    def test_search_stays_in_the_envelope_and_eliminates_duplicates(self):
        from pymoo.core.problem import Problem

        problem = Problem(
            n_var=2, n_obj=2, xl=np.array([0.0, 0.0]), xu=np.array([10.0, 20.0])
        )
        space = SearchSpace(lower=np.array([1.0, 10.0]), span=np.array([2.0, 5.0]))

        class Model:
            search_rows = np.array([0, 1, 2, 3])
            encode_x = None

            @staticmethod
            def predict_features(x):
                # Both objectives improve towards the lower corner of x0, so
                # an unbounded search would leave the envelope.
                return np.column_stack((x[:, 0], x[:, 0] + x[:, 1]))

        rng = np.random.default_rng(2)
        x = space.lower + rng.random((6, 2)) * space.span
        y = Model.predict_features(x)
        task = SimpleNamespace(problem=problem)

        designs, evaluations = optimize_neural(Model, task, x, y, 6, 12, 3, space)
        self.assertEqual(designs.shape, (12, 2))
        self.assertTrue(np.all(designs >= space.lower - 1e-12))
        self.assertTrue(np.all(designs <= space.lower + space.span + 1e-12))
        self.assertLessEqual(evaluations, 6 * 12)
        repeated, _ = optimize_neural(Model, task, x, y, 6, 12, 3, space)
        np.testing.assert_array_equal(designs, repeated)

        # Recording the populations of generations 1, 10, 20, ... only copies
        # them: the search returns the same designs.
        from src.generation_history import history_generations

        plain, plain_evaluations = optimize_neural(Model, task, x, y, 25, 12, 3, space)
        recorded = {}
        designs, evaluations = optimize_neural(
            Model, task, x, y, 25, 12, 3, space, generation_designs=recorded
        )
        np.testing.assert_array_equal(designs, plain)
        self.assertEqual(evaluations, plain_evaluations)
        self.assertEqual(tuple(recorded), history_generations(25))
        self.assertEqual(tuple(recorded), (1, 10, 20, 25))
        for population in recorded.values():
            # Designs of the task, not rows of the unit cube that is searched.
            self.assertEqual(population.shape[1], 2)
            self.assertTrue(np.all(population >= space.lower - 1e-12))
            self.assertTrue(np.all(population <= space.lower + space.span + 1e-12))
        # Generation 1 holds the offline rows, and the last one the final population.
        offline = {tuple(row) for row in np.round(x[Model.search_rows], 9)}
        self.assertTrue(offline <= {tuple(row) for row in np.round(recorded[1], 9)})
        self.assertEqual(
            {tuple(row) for row in recorded[25]}, {tuple(row) for row in designs}
        )


class OfficialVallinaTests(unittest.TestCase):
    """Weights equal those of the upstream statements, given rows and seed."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        x = rng.random((40, 3))
        cls.data = {
            "X_train": x,
            "y_train": np.column_stack((x[:, 0] + x[:, 1], 1.0 - x[:, 0] + x[:, 2])),
        }
        neural = dict(load_config(CONFIG_PATH)["neural"])
        neural.update(n_epochs=3, hidden_size=[8, 8])
        cls.neural = neural

    def _reference_config(self):
        config = {
            key: self.neural[key]
            for key in ("data_pruning", "n_epochs", "batch_size", "forward_lr", "forward_lr_decay")
        }
        config.update(use_wandb=False, save_ckpt_metric="rank_corr")
        return config

    def test_vallina_rows_are_split_90_10_without_pruning(self):
        import torch

        predictor = fit_official_predictor(
            "MultipleModels-Vallina", self.data, self.neural, 1, torch.device("cpu")
        )
        self.assertEqual(predictor.fit_size, 36)
        np.testing.assert_array_equal(predictor.search_rows, np.arange(40))

    def test_end2end_fit_equals_the_upstream_training_calls(self):
        import torch

        device = torch.device("cpu")
        predictor = fit_official_predictor(
            "End2End-Vallina", self.data, self.neural, 6, device
        )

        upstream = upstream_modules()
        tkwargs = upstream.data.tkwargs
        config = self._reference_config()
        set_seed(6)
        X = upstream_z_score(self.data["X_train"]).transform(self.data["X_train"])
        y = upstream_z_score(self.data["y_train"]).transform(self.data["y_train"])
        with tempfile.TemporaryDirectory() as store, contextlib.redirect_stdout(
            io.StringIO()
        ):
            model = upstream.end2end_nets.End2EndModel(
                n_dim=X.shape[1],
                n_obj=y.shape[1],
                hidden_size=[8, 8],
                save_path=os.path.join(store, "reference.pt"),
            ).to(**tkwargs)
            trainer = upstream.end2end_trainer.get_trainer("Vallina")(
                forward_model=model, config=config
            )
            train_loader, val_loader, test_loader = upstream.data.get_dataloader(
                X, y, X[:1], y[:1], val_ratio=0.9, batch_size=config["batch_size"]
            )
            trainer.launch(train_loader, val_loader, test_loader, retrain_model=True)

        self.assertTrue(predictor.joint)
        for ours, reference in zip(
            predictor.models[0].state_dict().values(), model.state_dict().values()
        ):
            self.assertTrue(torch.equal(ours, reference))

    def test_multiple_models_fit_equals_the_upstream_training_calls(self):
        import torch

        device = torch.device("cpu")
        predictor = fit_official_predictor(
            "MultipleModels-Vallina", self.data, self.neural, 7, device
        )

        upstream = upstream_modules()
        tkwargs = upstream.data.tkwargs
        config = self._reference_config()
        set_seed(7)
        X = upstream_z_score(self.data["X_train"]).transform(self.data["X_train"])
        y = upstream_z_score(self.data["y_train"]).transform(self.data["y_train"])
        with tempfile.TemporaryDirectory() as store, contextlib.redirect_stdout(
            io.StringIO()
        ):
            model = upstream.multiple_nets.MultipleModels(
                n_dim=X.shape[1],
                n_obj=y.shape[1],
                train_mode="Vallina",
                hidden_size=[8, 8],
                save_dir=store,
                save_prefix="reference",
            )
            model.set_kwargs(**tkwargs)
            trainer_func = upstream.multiple_trainer.get_trainer("Vallina")
            for which_obj in range(y.shape[1]):
                y0 = y[:, which_obj].copy().reshape(-1, 1)
                config["which_obj"] = which_obj
                config["input_shape"] = X[0].shape
                trainer = trainer_func(
                    model=list(model.obj2model.values())[which_obj], config=config
                )
                train_loader, val_loader, test_loader = upstream.data.get_dataloader(
                    X, y0, X[:1], y0[:1], val_ratio=0.9, batch_size=config["batch_size"]
                )
                trainer.launch(
                    train_loader, val_loader, test_loader, retrain_model=True
                )

        self.assertFalse(predictor.joint)
        for ours, reference in zip(predictor.models, model.obj2model.values()):
            for a, b in zip(ours.state_dict().values(), reference.state_dict().values()):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
