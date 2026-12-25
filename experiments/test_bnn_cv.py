"""Regression tests for K-fold BNN training-budget selection."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from experiments import sample_size_common as common
from experiments.method_registry import METHOD_REGISTRY
from src.models import BNNRegressor


class _StepSelectionBNN:
    def __init__(self, max_steps, random_state, **kwargs):
        del kwargs
        self.max_steps = int(max_steps)
        self.random_state = int(random_state)

    def fit(self, X, y, *, validation_data=None, **kwargs):
        del X, y, validation_data, kwargs
        # The production fold seed uniquely identifies both indices.
        objective_index = (self.random_state - 7) // 9176
        remainder = self.random_state - 7 - 9176 * objective_index
        fold_index = remainder // 1009
        self.best_validation_step = min(
            self.max_steps,
            100 * (fold_index + objective_index + 1),
        )
        self.best_validation_loss = float(fold_index + objective_index / 10)
        return self


class BNNKFoldTests(unittest.TestCase):
    def test_fold_median_selects_one_budget_per_objective(self):
        x = np.arange(60, dtype=float).reshape(20, 3)
        y = np.column_stack([x[:, 0], x[:, 1]])
        config = {
            "max_steps": 1000,
            "cv_folds": 5,
            "validation_interval": 100,
            "validation_patience": 2,
            "min_validation_steps": 100,
            "validation_samples": 2,
            "final_step_rule": "median",
        }
        with (
            patch.object(common, "BNN_CONFIG", config),
            patch("src.models.BNNRegressor", _StepSelectionBNN),
        ):
            selected = common._select_bnn_training_steps(
                {"X_train": x, "y_train": y}, model_seed=7
            )

        np.testing.assert_array_equal(selected["selected_steps"], [300, 400])
        self.assertEqual(selected["fold_best_steps"].shape, (5, 2))
        self.assertEqual(selected["fold_best_losses"].shape, (5, 2))

    def test_oof_budget_is_tuned_only_on_outer_training_rows(self):
        spec = METHOD_REGISTRY["BNN + NSGA-II + EBU-DR"]
        x = np.arange(30, dtype=float).reshape(10, 3)
        y = x[:, 0].copy()
        with (
            patch.object(common, "_fit_bnn_validation_probe") as probe,
            patch("src.models.BNNRegressor") as regressor,
        ):
            probe.return_value.best_validation_step = 700
            common._oof_model_factory(spec)(0, 2, 17).fit(x, y)
        _, _, inner_x, inner_y, val_x, val_y = probe.call_args.args
        self.assertFalse(set(inner_y) & set(val_y))
        np.testing.assert_array_equal(np.sort(np.r_[inner_y, val_y]), y)
        np.testing.assert_array_equal(inner_x[:, 0], inner_y)
        np.testing.assert_array_equal(val_x[:, 0], val_y)
        regressor.assert_called_once_with(max_steps=700, random_state=17)
        regressor.return_value.fit.assert_called_once_with(x, y)

    def test_validation_is_checked_every_configured_interval(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(12, 2))
        y = x[:, 0] - 0.3 * x[:, 1]
        model = BNNRegressor(
            hidden=4,
            max_steps=300,
            prediction_samples=2,
            random_state=5,
        )
        model.fit(
            x[:8],
            y[:8],
            validation_data=(x[8:], y[8:]),
            validation_interval=100,
            validation_patience=10,
            min_validation_steps=100,
            validation_samples=2,
        )
        self.assertEqual(model.validation_checks, 3)
        self.assertIn(model.best_validation_step, (100, 200, 300))
        self.assertEqual(model.training_steps, 300)


if __name__ == "__main__":
    unittest.main()
