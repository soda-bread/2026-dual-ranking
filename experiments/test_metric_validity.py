"""The hypervolume and the errors of the surrogate are valid each on their own.

An error that cannot be computed, or is not a finite number, is recorded as
NaN.  It does not fail the run, remove its hypervolume from the statistics or
the ranks, or schedule the run again.
"""

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import sample_size_common
from experiments.method_registry import METHOD_REGISTRY
from experiments.sample_size_summary import summarize
from src.metrics import (
    candidate_metric_context,
    error_or_nan,
    evaluate_final_candidates,
    mse_or_nan,
)
from src.off_moo_statistics import ALL_TASKS


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


class ErrorValueTests(unittest.TestCase):
    def test_an_error_that_is_not_a_finite_number_is_nan(self):
        truth = np.array([[0.0, 1.0], [2.0, 3.0]])
        self.assertEqual(mse_or_nan(truth, truth + 1.0), 1.0)
        for prediction in (
            np.array([[0.0, np.nan], [2.0, 3.0]]),
            np.array([[0.0, np.inf], [2.0, 3.0]]),
            # The square is too large for a float.
            np.full((2, 2), 1e200),
        ):
            self.assertTrue(np.isnan(_quiet(mse_or_nan, truth, prediction)))
        self.assertTrue(np.isnan(mse_or_nan(np.array([[np.nan, 1.0]]), np.array([[0.0, 1.0]]))))
        # Arrays that do not belong together are a mistake of the caller.
        with self.assertRaises(ValueError):
            mse_or_nan(truth, truth[:1])

    def test_a_failing_computation_gives_nan_and_a_warning(self):
        self.assertEqual(error_or_nan(lambda: 0.25, "MSEpre"), 0.25)
        with self.assertWarnsRegex(RuntimeWarning, "MSEpre is not available .*LinAlgError"):
            value = error_or_nan(lambda: np.linalg.cholesky(-np.eye(2)), "MSEpre")
        self.assertTrue(np.isnan(value))
        with self.assertWarnsRegex(RuntimeWarning, "MSEpre is not a finite number"):
            self.assertTrue(np.isnan(error_or_nan(lambda: float("inf"), "MSEpre")))

    def test_the_final_evaluation_keeps_its_hypervolume(self):
        from pymoo.core.problem import Problem

        class Sum(Problem):
            name = "re21"

            def __init__(self):
                super().__init__(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = np.column_stack((x.sum(axis=1), 2.0 - x.sum(axis=1)))

        metrics = candidate_metric_context("re21", None, np.array([[0.0, 0.0], [2.0, 2.0]]))
        designs = np.array([[0.25, 0.5], [0.5, 0.25], [0.75, 0.0]])
        reference = evaluate_final_candidates(Sum(), designs, metrics)

        def fails(_):
            raise RuntimeError("the surrogate is broken")

        cases = {
            "a predictor that raises": {"surrogate_predict": fails},
            "predictions of another shape": {"surrogate_predict": lambda x: np.zeros((len(x), 5))},
            "an array of another shape": {"surrogate_y": np.zeros((2, 2))},
            "no finite prediction": {"surrogate_y": np.full((3, 2), np.nan)},
        }
        for label, arguments in cases.items():
            with self.subTest(case=label):
                evaluation = _quiet(evaluate_final_candidates, Sum(), designs, metrics, **arguments)
                self.assertTrue(np.isnan(evaluation["MSEsur_real"]))
                for name in ("HVreal", "HVreal_75th", "HVreal_50th"):
                    self.assertEqual(evaluation[name], reference[name])
                np.testing.assert_array_equal(evaluation["candidates"], reference["candidates"])
                # An archive can store the predictions as numbers.
                self.assertEqual(evaluation["surrogate_y"].shape, (3, 2))
                self.assertTrue(np.isnan(evaluation["surrogate_y"]).all())
        with self.assertWarnsRegex(RuntimeWarning, "could not predict .*the surrogate is broken"):
            evaluate_final_candidates(Sum(), designs, metrics, surrogate_predict=fails)


class SavedSuccessTests(unittest.TestCase):
    """A run succeeds when its hypervolume is valid."""

    ROW = {
        "status": "success", "MSEpre": 0.5, "MSEsur_real": 0.25,
        "HVreal": 4.0, "HVreal_75th": 3.5, "HVreal_50th": 3.0,
    }

    def test_only_the_hypervolume_decides_a_saved_success(self):
        self.assertTrue(sample_size_common.valid_success(self.ROW))
        for name in ("MSEpre", "MSEsur_real"):
            for value in ("", "nan", float("nan"), None):
                self.assertTrue(sample_size_common.valid_success({**self.ROW, name: value}))
            without = {key: value for key, value in self.ROW.items() if key != name}
            self.assertTrue(sample_size_common.valid_success(without))
        for name in ("HVreal", "HVreal_75th", "HVreal_50th"):
            for value in ("", "nan", float("inf")):
                self.assertFalse(sample_size_common.valid_success({**self.ROW, name: value}))
        self.assertFalse(sample_size_common.valid_success({**self.ROW, "status": "failed"}))

    @staticmethod
    def _detail(mse_sur_real, hv_real=4.0):
        return {
            "seed": 1, "time": 0.1, "solution_count": 2, "submitted_solution_count": 2,
            "mse_sur_real": mse_sur_real, "hv_real": hv_real,
            "hv_percentiles": {"HVreal_75th": 3.5, "HVreal_50th": 3.0},
            "candidate_arrays": {"X": np.zeros((2, 2)), "F_real": np.zeros((2, 2))},
        }

    def _primary_rows(self, mse_pre, detail):
        spec = METHOD_REGISTRY["GPR-RBF + NSGA-II"]
        prepared = {
            "data": {}, "problem": None, "pair": (None, None), "use_surrogate": "GPR_uncertainty",
            "mse_pre": mse_pre, "hv": None, "obj_min": np.zeros(2), "obj_max": np.ones(2),
            "normalized_ref_point": np.full(2, 2.2), "training_time": 0.0, "model_seed": 1,
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.experiment.run_experiment", return_value={"run_details": [detail]}),
            # The mocked search takes no initial population from the empty data.
            patch.object(sample_size_common, "offline_initial_population", return_value=None),
        ):
            rows, _ = sample_size_common._run_prepared_predictor_method(
                prepared, Path(directory), "zdt1", 20, 1, spec, [1], 3, 4,
                survival_bundle=(None, 0.0),
            )
            archived = bool(rows[0].get("candidate_file")) and (
                Path(directory) / rows[0]["candidate_file"]
            ).is_file()
        return rows[0], archived

    def test_a_primary_run_with_an_invalid_error_is_a_success(self):
        nan = float("nan")
        for mse_pre, mse_sur_real in ((0.5, 0.25), (nan, 0.25), (0.5, nan), (nan, nan)):
            with self.subTest(MSEpre=mse_pre, MSEsur_real=mse_sur_real):
                row, archived = self._primary_rows(mse_pre, self._detail(mse_sur_real))
                self.assertEqual((row["status"], row["error_message"]), ("success", ""))
                self.assertTrue(archived)
                self.assertEqual((row["HVreal"], row["HVreal_75th"], row["HVreal_50th"]), (4.0, 3.5, 3.0))
                np.testing.assert_equal((row["MSEpre"], row["MSEsur_real"]), (mse_pre, mse_sur_real))
                self.assertTrue(sample_size_common.valid_success(row))
        # The hypervolume itself still has to be a number.
        row, archived = self._primary_rows(0.5, self._detail(0.25, hv_real=nan))
        self.assertEqual((row["status"], row["error_message"]), ("failed", "non-finite hypervolume"))
        self.assertFalse(archived)

    def test_a_classical_baseline_run_with_an_invalid_error_is_a_success(self):
        from experiments.baseline import batch_experiments as batch

        spec = METHOD_REGISTRY["TGPR-MO"]
        nan = float("nan")
        for mse_pre, mse_sur_real in ((0.5, 0.25), (nan, nan)):
            detail = {**self._detail(mse_sur_real), "offline_test_mse": mse_pre}
            with (
                self.subTest(MSEpre=mse_pre),
                tempfile.TemporaryDirectory() as directory,
                patch.object(batch, "_run_tgpr_mo_problem", return_value=[detail]),
            ):
                rows = sample_size_common._run_baseline_group(
                    Path(directory), "zdt1", 20, 1, spec, [1], n_gen=3, pop_size=4,
                )
                self.assertEqual((rows[0]["status"], rows[0]["error_message"]), ("success", ""))
                self.assertEqual(rows[0]["HVreal"], 4.0)
                np.testing.assert_equal((rows[0]["MSEpre"], rows[0]["MSEsur_real"]), (mse_pre, mse_sur_real))
                self.assertTrue((Path(directory) / rows[0]["candidate_file"]).is_file())

    def test_every_runner_records_nan_for_a_test_error_it_cannot_compute(self):
        from experiments.DL_MOBO_baseline.core import test_mse
        from experiments.baseline.batch_experiments import _compute_offline_test_mse
        from experiments.generative_baseline.core import _proxy_mse

        x, y = np.zeros((2, 3)), np.zeros((2, 2))
        data = {"X_test": x, "y_test": y}

        def fails(_):
            raise RuntimeError("the surrogate is broken")

        for predict in (fails, lambda _: np.full((2, 2), np.nan), lambda _: np.zeros((3, 2))):
            predictor = SimpleNamespace(predict=predict)
            with patch(
                "experiments.baseline.batch_experiments.generate_offline_test_dataset",
                return_value=(x, y),
            ):
                for calculate in (
                    lambda: _compute_offline_test_mse(None, {}, predictor.predict),
                    lambda: test_mse(predictor, data),
                    lambda: _proxy_mse("ParetoFlow", SimpleNamespace(proxy=predictor), data),
                ):
                    self.assertTrue(np.isnan(_quiet(calculate)))


def _row(method, problem="zdt1", opt_seed=1, **values):
    row = {
        "dataset_source": "official_pool", "protocol_version": f"{method}-protocol",
        "problem": problem, "method": method, "training_size": 100, "offline_seed": 1,
        "opt_seed": opt_seed, "MSEpre": 1.0, "MSEsur_real": 1.0, "HVreal": 1.0,
        # Bounds that put the ZDT1 nadir point at one; its reference is 2.2 times that.
        "objective_min": "[0.0, 0.0]", "objective_max": "[1.0, 7.8250663]",
        "hv_reference_point_normalized": "[2.2, 2.2]", "status": "success",
    }
    row.update(values)
    return row


class SummaryTests(unittest.TestCase):
    @staticmethod
    def _summarize(rows, **options):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(rows).to_csv(root / "results_fixture.csv", index=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                problem, ranks, _ = summarize(root, root / "summary", write_plots=False, **options)
            stale = pd.read_csv(root / "summary" / "csv" / "stale_protocol_rows.csv")
        return problem, ranks, [str(item.message) for item in caught], stale

    @staticmethod
    def _overall(ranks, metric, column="mean_rank"):
        rows = ranks.loc[(ranks["metric"] == metric) & (ranks["task_type"] == ALL_TASKS)]
        return rows.set_index("method")[column].to_dict()

    def test_an_invalid_error_leaves_the_hypervolume_statistics_and_ranks(self):
        rows = [
            _row("A", opt_seed=1, HVreal=0.9, MSEpre=0.1),
            # A's errors are invalid in the second run.
            _row("A", opt_seed=2, HVreal=0.7, MSEpre=None, MSEsur_real=None),
            _row("B", opt_seed=1, HVreal=0.5, MSEpre=0.3),
            _row("B", opt_seed=2, HVreal=0.8, MSEpre=0.2),
        ]
        problem, ranks, messages, _ = self._summarize(rows)
        statistics = problem.set_index(["method", "metric"])
        # Both runs of A count for the hypervolume ...
        self.assertEqual(statistics.loc[("A", "HVreal"), "runs"], 2)
        self.assertAlmostEqual(statistics.loc[("A", "HVreal"), "mean"], 0.8)
        self.assertEqual(self._overall(ranks, "HVreal"), {"A": 1.5, "B": 1.5})
        self.assertEqual(self._overall(ranks, "HVreal", "seeds"), {"A": 2, "B": 2})
        # ... and one of them for the errors.
        self.assertEqual(statistics.loc[("A", "MSEpre"), "runs"], 1)
        self.assertEqual(statistics.loc[("A", "MSEpre"), "mean"], 0.1)
        self.assertEqual(statistics.loc[("B", "MSEpre"), "runs"], 2)
        # As in the upstream script, B is ranked alone in the second run and
        # is first there; A is first in the one run it is ranked in.
        self.assertEqual(self._overall(ranks, "MSEpre", "seeds"), {"A": 1, "B": 2})
        self.assertEqual(self._overall(ranks, "MSEpre"), {"A": 1.0, "B": 1.5})
        self.assertTrue(any("1 successful runs have no finite MSEpre" in text for text in messages))
        # On complete cases the second run enters the error rank of neither.
        _, complete, _, _ = self._summarize(rows, only_complete_cases=True)
        self.assertEqual(self._overall(complete, "MSEpre", "seeds"), {"A": 1, "B": 1})
        self.assertEqual(self._overall(complete, "MSEpre"), {"A": 1.0, "B": 2.0})
        self.assertEqual(self._overall(complete, "HVreal"), {"A": 1.5, "B": 1.5})

    def test_rows_of_a_removed_method_take_no_part(self):
        from experiments.method_registry import ALL_METHOD_SPECS, REMOVED_METHODS

        self.assertEqual(len(REMOVED_METHODS), 8)
        self.assertFalse(set(REMOVED_METHODS) & set(ALL_METHOD_SPECS))
        removed = "GPR-RBF + NSGA-II + EBU-only"
        self.assertIn(removed, REMOVED_METHODS)
        self.assertIn("QR + NSGA-II + EBU-only-ori-sorting", REMOVED_METHODS)
        rows = [
            _row("A", HVreal=0.6), _row("B", HVreal=0.4),
            # An old result that would be first.
            _row(removed, HVreal=0.9),
        ]
        problem, ranks, messages, stale = self._summarize(rows)
        self.assertEqual(set(problem["method"]), {"A", "B"})
        self.assertEqual(self._overall(ranks, "HVreal"), {"A": 1.0, "B": 2.0})
        self.assertTrue(any(
            "Excluded 1 rows of methods that were removed" in text and removed in text
            for text in messages
        ))
        self.assertEqual(stale["method"].tolist(), [removed])

    def test_a_missing_run_is_ranked_as_upstream_or_on_complete_cases(self):
        # Two runs on two problems.  C is last wherever it has a result and
        # has none on RE21 in the second run.
        hypervolume = {
            ("A", "zdt1"): (0.9, 0.9), ("B", "zdt1"): (0.8, 0.8), ("C", "zdt1"): (0.1, 0.1),
            ("A", "re21"): (0.9, 0.5), ("B", "re21"): (0.8, 0.6), ("C", "re21"): (0.1, None),
        }
        rows = [
            _row(method, problem=problem, opt_seed=seed, HVreal=value)
            for (method, problem), values in hypervolume.items()
            for seed, value in enumerate(values, start=1) if value is not None
        ]
        from src.problem_specs import get_nadir_point

        # As for ZDT1: bounds that put the nadir point of RE21 at one.
        nadir = get_nadir_point("re21")
        for row in rows:
            if row["problem"] == "re21":
                row["objective_max"] = str(nadir.tolist())

        problem, ranks, messages, _ = self._summarize(rows, only_complete_cases=True)
        # Complete cases: the pair (run 2, RE21) is left out for every method,
        # so all three are ranked on the same three pairs.
        self.assertEqual(self._overall(ranks, "HVreal", "cells"), {"A": 3, "B": 3, "C": 3})
        self.assertEqual(self._overall(ranks, "HVreal", "cells_total"), {"A": 4, "B": 4, "C": 4})
        self.assertEqual(self._overall(ranks, "HVreal"), {"A": 1.0, "B": 2.0, "C": 3.0})
        self.assertTrue(any("Results are missing" in text for text in messages))
        # Mean and Std still use every run that a method has.
        statistics = problem.loc[problem["metric"] == "HVreal"].set_index(["method", "problem"])
        self.assertEqual(statistics.loc[("B", "re21"), "runs"], 2)
        self.assertEqual(statistics.loc[("C", "re21"), "runs"], 1)

        # The default is the rank of the upstream script.  It ranks run 2 on
        # RE21 among A and B alone: B is first there and A second, and C is
        # averaged over ZDT1 only.
        _, upstream, upstream_messages, _ = self._summarize(rows)
        self.assertEqual(self._overall(upstream, "HVreal", "cells"), {"A": 4, "B": 4, "C": 3})
        self.assertEqual(self._overall(upstream, "HVreal"), {"A": 1.25, "B": 1.75, "C": 3.0})
        self.assertTrue(any(
            "Results are missing" in text and "each run is ranked on the problems it has" in text
            for text in upstream_messages
        ))
        _, explicit, _, _ = self._summarize(rows, only_complete_cases=False)
        self.assertEqual(self._overall(explicit, "HVreal"), self._overall(upstream, "HVreal"))


if __name__ == "__main__":
    unittest.main()
