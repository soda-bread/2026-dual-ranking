"""Metrics of selected generations are recorded without changing the search."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.problems import get_problem

from experiments.sample_size_summary import generation_curves, summarize
from src.experiment import run_experiment
from src.generation_history import (
    HISTORY_COLUMN,
    CallbackChain,
    PopulationSnapshots,
    collect_history,
    history_from_json,
    history_generations,
    history_to_json,
)
from src.metrics import candidate_metric_context


class RecordingTests(unittest.TestCase):
    def test_recorded_generations_are_the_first_every_tenth_and_the_last(self):
        self.assertEqual(history_generations(100), (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100))
        self.assertEqual(history_generations(25), (1, 10, 20, 25))
        self.assertEqual(history_generations(3), (1, 3))
        self.assertEqual(history_generations(1), (1,))
        self.assertEqual(history_generations(6, step=2), (1, 2, 4, 6))
        with self.assertRaises(ValueError):
            history_generations(0)

    def test_snapshots_copy_the_population_of_the_selected_generations(self):
        first, second = PopulationSnapshots((1, 4, 6)), PopulationSnapshots((2,))
        result = minimize(
            get_problem("zdt1"), NSGA2(pop_size=8), ("n_gen", 6), seed=1,
            callback=CallbackChain(first, None, second), verbose=False,
        )
        self.assertEqual(sorted(first.snapshots), [1, 4, 6])
        self.assertEqual(sorted(second.snapshots), [2])
        np.testing.assert_array_equal(first.snapshots[6]["X"], result.pop.get("X"))
        self.assertEqual(first.snapshots[1]["X"].shape, (8, 30))
        self.assertFalse(np.array_equal(first.snapshots[1]["X"], first.snapshots[6]["X"]))
        # The same search without a recorder returns the same population.
        plain = minimize(get_problem("zdt1"), NSGA2(pop_size=8), ("n_gen", 6), seed=1, verbose=False)
        np.testing.assert_array_equal(plain.pop.get("X"), result.pop.get("X"))

    def test_history_is_a_json_column_with_one_list_per_metric(self):
        def score(snapshot):
            if snapshot == "bad":
                raise ValueError("nothing feasible")
            return {"HVreal": snapshot, "solution_count": 3}

        history = collect_history(
            {10: "bad", 1: 0.5, 20: 9.0}, score, known={20: {"HVreal": 0.75, "solution_count": 4}},
        )
        self.assertEqual(history, {
            "generation": [1, 10, 20], "HVreal": [0.5, None, 0.75], "solution_count": [3, None, 4],
        })
        text = history_to_json(history)
        self.assertEqual(history_from_json(text), history)
        self.assertEqual(history_to_json(collect_history({1: np.nan}, lambda value: {"HVreal": value})),
                         '{"generation": [1], "HVreal": [null]}')
        self.assertEqual(history_to_json(None), "")
        self.assertEqual(history_to_json({"generation": []}), "")
        for text in (None, "", float("nan"), "not json", "[1]", '{"generation": [1], "HVreal": []}'):
            self.assertIsNone(history_from_json(text))


class RunnerTests(unittest.TestCase):
    def _run(self, **options):
        from pymoo.operators.survival.rank_and_crowding import RankAndCrowding

        problem = get_problem("zdt1", n_var=4)
        hv, lower, upper = candidate_metric_context(
            "zdt1", None, np.array([[0.0, 0.0], [1.0, 7.8250663]]),
        )
        models = [_SumModel(0), _SumModel(1)]
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_experiment(
                problem=problem, problem_name="zdt1", n_gen=12, pop_size=8,
                use_surrogate="GPR", model_f1=models[0], model_f2=models[1], models=models,
                survival_function=RankAndCrowding(), obj_min=lower, obj_max=upper, hv=hv,
                use_callback=False, seeds=[3], print_normalization_info=False,
                plot_seed_objectives=False, final_output_size=8, report_test_mse=False,
                **options,
            )
        return result["run_details"][0]

    def test_runner_scores_the_recorded_generations_like_the_final_population(self):
        plain = self._run()
        self.assertIsNone(plain["generation_metrics"])
        detail = self._run(history_generations=history_generations(12))
        # Recording leaves the search and its budget unchanged.
        self.assertEqual(detail["hv_real"], plain["hv_real"])
        self.assertEqual(detail["surrogate_evaluation_count"], plain["surrogate_evaluation_count"])

        history = detail["generation_metrics"]
        self.assertEqual(history["generation"], [1, 10, 12])
        self.assertEqual(
            set(history),
            {"generation", "MSEsur_real", "HVreal", "HVreal_75th", "HVreal_50th", "solution_count"},
        )
        self.assertEqual(history["solution_count"], [8, 8, 8])
        # The last recorded generation is the returned population.
        self.assertEqual(history["HVreal"][-1], detail["hv_real"])
        self.assertEqual(history["MSEsur_real"][-1], detail["mse_sur_real"])
        self.assertEqual(
            [history[name][-1] for name in ("HVreal_75th", "HVreal_50th")],
            list(detail["hv_percentiles"].values()),
        )
        self.assertTrue(all(np.isfinite(history["HVreal"])))
        self.assertNotEqual(history["HVreal"][0], history["HVreal"][-1])
        json.loads(history_to_json(history))


class _SumModel:
    """Cheap deterministic surrogate: a different smooth function per objective."""

    def __init__(self, objective):
        self.objective = objective

    def predict(self, x, *args, **kwargs):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        value = x[:, :1] if self.objective == 0 else 1.0 - x[:, :1] + x[:, 1:].sum(axis=1, keepdims=True)
        return value, np.zeros_like(value)


class CurveTests(unittest.TestCase):
    @staticmethod
    def _row(method, offline_seed, opt_seed, values):
        return {
            "dataset_source": "official_pool", "protocol_version": f"{method}-protocol",
            "problem": "zdt1", "method": method, "training_size": 100,
            "offline_seed": offline_seed, "opt_seed": opt_seed,
            "MSEsur_real": 1.0, "HVreal": values[-1], "HVreal_75th": 0.5, "HVreal_50th": 0.25,
            "objective_min": "[0.0, 0.0]", "objective_max": "[1.0, 7.8250663]",
            "hv_reference_point_normalized": "[2.2, 2.2]", "status": "success",
            HISTORY_COLUMN: history_to_json({
                "generation": [1, 10], "HVreal": list(values), "MSEsur_real": [2.0, 1.0],
            }),
        }

    def test_curves_average_optimizer_seeds_inside_each_offline_dataset(self):
        rows = [
            self._row("A", 1, 1, (1.0, 2.0)),
            self._row("A", 1, 2, (3.0, 4.0)),
            self._row("A", 2, 1, (6.0, 9.0)),
            # A row without a record, as the baselines write.
            dict(self._row("B", 1, 1, (0.0, 0.0)), **{HISTORY_COLUMN: ""}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(rows).to_csv(root / "results_fixture.csv", index=False)
            summarize(root, root / "summary", write_plots=False)
            curves = pd.read_csv(root / "summary" / "csv" / "generation_curves.csv")
        self.assertEqual(curves["method"].tolist(), ["A", "A"])
        self.assertEqual(curves["generation"].tolist(), [1, 10])
        self.assertEqual(curves["offline_seeds"].tolist(), [2, 2])
        # Dataset 1 averages to (2, 3); with dataset 2 the curve is (4, 6).
        self.assertEqual(curves["HVreal"].tolist(), [4.0, 6.0])
        self.assertEqual(curves["MSEsur_real"].tolist(), [2.0, 1.0])
        self.assertTrue(curves["HVreal_75th"].isna().all())
        self.assertTrue(generation_curves(pd.DataFrame(rows).drop(columns=HISTORY_COLUMN)).empty)


if __name__ == "__main__":
    unittest.main()
