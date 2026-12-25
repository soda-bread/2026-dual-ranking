"""Tests for fixed per-worker AutoGluon QR resources."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.models import autogluon_qr_fit_predict
from experiments.sample_size_common import _OOFQRModel


class _FakeTabularPredictor:
    last_fit_kwargs = None

    def __init__(self, **kwargs):
        self.quantile_levels = kwargs["quantile_levels"]

    def fit(self, **kwargs):
        type(self).last_fit_kwargs = kwargs
        return self

    def predict(self, data):
        return pd.DataFrame(
            {
                level: np.zeros(len(data), dtype=float)
                for level in self.quantile_levels
            }
        )


class QRResourceTests(unittest.TestCase):
    def test_oof_fitting_does_not_predict_before_validation(self):
        x = np.zeros((12, 2))
        y = np.zeros(len(x))
        with (
            patch("src.models.autogluon_qr_fit_path", return_value="fitted") as fit,
            patch("src.models.autogluon_qr_load_path", return_value=Mock()) as load,
            patch("src.models.autogluon_qr_predict") as predict,
        ):
            model = _OOFQRModel(random_state=7).fit(x, y)
        fit.assert_called_once()
        load.assert_called_once_with("fitted")
        predict.assert_not_called()
        self.assertIs(model.model, load.return_value)

    def test_qr_fit_uses_one_cpu_and_no_gpu_by_default(self):
        autogluon = ModuleType("autogluon")
        tabular = ModuleType("autogluon.tabular")
        tabular.TabularPredictor = _FakeTabularPredictor
        autogluon.tabular = tabular
        fake_modules = {
            "autogluon": autogluon,
            "autogluon.tabular": tabular,
        }

        x = np.asarray([[0.0], [1.0]], dtype=float)
        y = np.asarray([0.0, 1.0], dtype=float)
        with patch.dict(sys.modules, fake_modules):
            prediction, model = autogluon_qr_fit_predict(x, y, x)

        self.assertEqual(_FakeTabularPredictor.last_fit_kwargs["num_cpus"], 1)
        self.assertEqual(_FakeTabularPredictor.last_fit_kwargs["num_gpus"], 0)
        self.assertEqual(prediction.shape, (2, 4))
        finalizer = getattr(model, "_experiment_cleanup_finalizer", None)
        if finalizer is not None and finalizer.alive:
            finalizer()

    def test_invalid_qr_resource_limits_are_rejected(self):
        autogluon = ModuleType("autogluon")
        tabular = ModuleType("autogluon.tabular")
        tabular.TabularPredictor = _FakeTabularPredictor
        autogluon.tabular = tabular
        fake_modules = {
            "autogluon": autogluon,
            "autogluon.tabular": tabular,
        }
        x = np.asarray([[0.0], [1.0]], dtype=float)
        y = np.asarray([0.0, 1.0], dtype=float)

        with patch.dict(sys.modules, fake_modules):
            with self.assertRaisesRegex(ValueError, "num_cpus"):
                autogluon_qr_fit_predict(x, y, x, num_cpus=0)
            with self.assertRaisesRegex(ValueError, "num_gpus"):
                autogluon_qr_fit_predict(x, y, x, num_gpus=-1)


if __name__ == "__main__":
    unittest.main()
