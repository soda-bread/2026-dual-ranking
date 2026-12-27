from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.d_best import PROTOCOL_VERSION as D_BEST_PROTOCOL_VERSION
from experiments.method_registry import D_BEST_METHOD
from experiments.sample_size_summary import summarize
from experiments.sample_size_common import current_protocol_version
from experiments.DL_MOBO_baseline.core import current_protocol_version as dl_protocol_version
from experiments.generative_baseline import (
    PROTOCOL_VERSION as GENERATIVE_PROTOCOL_VERSION,
)
from src.off_moo_statistics import ALL_TASKS
from src.problem_specs import get_nadir_point


def _row(method, **overrides):
    row = {
        "dataset_source": "official_pool",
        "protocol_version": f"{method}-protocol",
        "problem": "zdt1",
        "method": method,
        "training_size": 100,
        "offline_seed": 1,
        "opt_seed": 1,
        "MSEpre": 1.0,
        "MSEsur_real": 1.0,
        "HVreal": 1.0,
        # Bounds that put the ZDT1 nadir point at one; its reference is 2.2 times that.
        "objective_min": "[0.0, 0.0]",
        "objective_max": "[1.0, 7.8250663]",
        "hv_reference_point_normalized": "[2.2, 2.2]",
        "status": "success",
    }
    row.update(overrides)
    if row["problem"] != "zdt1":
        # The same construction for another problem: its nadir point at one.
        nadir = get_nadir_point(row["problem"])
        row["objective_min"] = json.dumps([0.0] * len(nadir))
        row["objective_max"] = json.dumps(nadir.tolist())
        row["hv_reference_point_normalized"] = json.dumps([2.2] * len(nadir))
    return row


def _overall(ranks, metric="HVreal", column="mean_rank"):
    rows = ranks.loc[(ranks["metric"] == metric) & (ranks["task_type"] == ALL_TASKS)]
    return rows.set_index("method")[column].to_dict()


class CombinedSummaryTests(unittest.TestCase):
    def test_summary_uses_portable_manifest_and_official_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            custom, official = root / "custom", root / "official"
            (custom / "results").mkdir(parents=True)
            official.mkdir()
            settings = {"ebu_dr": {"n_folds": 2}}
            (custom / "experiment_manifest.json").write_text(json.dumps({
                "config": "/unavailable/config.yaml", "method_settings": settings,
            }))
            method = "GPR-RBF + NSGA-II + EBU-DR"
            primary_row = _row(method, protocol_version=current_protocol_version(
                "official_pool", method, method_settings=settings,
            ))
            pd.DataFrame([primary_row]).to_csv(custom / "results" / "results_gpr_rbf_ebu_dr.csv", index=False)
            baseline = "DDMOEA-GAN"
            pd.DataFrame([_row(baseline, protocol_version=current_protocol_version(
                "official_pool", baseline, method_settings={},
            ))]).to_csv(official / "uncertainty_aware_baselines.csv", index=False)

            problem, ranks, _ = summarize([custom, official], root / "summary", write_plots=False)
            self.assertEqual(
                {path.name for path in (root / "summary" / "csv").glob("*.csv")},
                {
                    "protocol_inventory.csv", "failed_runs.csv", "stale_protocol_rows.csv",
                    "superseded_configuration_rows.csv", "mean_std.csv", "average_rank.csv",
                },
            )
            written = pd.read_csv(root / "summary" / "csv" / "mean_std.csv")
            self.assertEqual(len(written), len(problem))
            written = pd.read_csv(root / "summary" / "csv" / "average_rank.csv")
            self.assertEqual(len(written), len(ranks))
            self.assertEqual(set(problem["method"]), {method, baseline})
            # Primary methods and baselines both report the test error.
            self.assertEqual(
                set(problem.loc[problem["metric"] == "MSEpre", "method"]), {method, baseline}
            )
            problem, _, _ = summarize(custom, root / "primary-summary", write_plots=False)
            self.assertEqual(set(problem["metric"]), {"MSEpre", "HVreal", "MSEsur_real"})
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 1 rows"):
                problem, ranks, _ = summarize(
                    custom, root / "stale", write_plots=False, method_settings={},
                )
            self.assertTrue(problem.empty and ranks.empty)

    def test_mean_std_and_rank_are_those_of_the_benchmark(self):
        # Three runs: two optimization seeds on dataset 1 and one on dataset 2.
        runs = [(1, 1), (1, 2), (2, 1)]
        hypervolume = {
            ("A", "zdt1"): (0.9, 0.5, 0.7),
            ("B", "zdt1"): (0.6, 0.5, 0.8),
            ("C", "zdt1"): (0.3, 0.2, 0.1),
            ("A", "re21"): (0.4, 0.4, 0.2),
            ("B", "re21"): (0.5, 0.1, 0.3),
            # C has no result on RE21 in the third run.
            ("C", "re21"): (0.6, 0.7, None),
        }
        rows = [
            _row(method, problem=problem, offline_seed=offline, opt_seed=opt, HVreal=value)
            for (method, problem), values in hypervolume.items()
            for (offline, opt), value in zip(runs, values)
            if value is not None
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(rows).to_csv(root / "results_fixture.csv", index=False)
            # The ranks of the upstream script, which ranks a run on the
            # problems it has.  The default leaves a (run, problem) pair that
            # not every method has out for all methods (test_metric_validity).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                problem, ranks, _ = summarize(
                    root, root / "summary", write_plots=False, only_complete_cases=False,
                )

        # Mean and Std: over the runs, with the population standard deviation.
        statistics = problem.loc[problem["metric"] == "HVreal"].set_index(["method", "problem"])
        for key, values in hypervolume.items():
            values = [value for value in values if value is not None]
            self.assertEqual(statistics.loc[key, "runs"], len(values))
            self.assertAlmostEqual(statistics.loc[key, "mean"], np.mean(values))
            self.assertAlmostEqual(statistics.loc[key, "std"], np.std(values))
        self.assertAlmostEqual(statistics.loc[("C", "re21"), "std"], 0.05)
        self.assertEqual(statistics.loc[("A", "zdt1"), "task_type"], "Synthetic")
        self.assertEqual(statistics.loc[("A", "re21"), "task_type"], "RE Suite")

        # Rank: the methods are ranked on each problem within a run (ties share
        # the average rank, a missing result has no rank), a run's ranks are
        # averaged over the problems, and the runs give the mean and the Std.
        per_run = {
            "Synthetic": {"A": [1, 1.5, 2], "B": [2, 1.5, 1], "C": [3, 3, 3]},
            "RE Suite": {"A": [3, 2, 2], "B": [2, 3, 1], "C": [1, 1]},
            ALL_TASKS: {"A": [2, 1.75, 2], "B": [2, 2.25, 1], "C": [2, 2, 3]},
        }
        hv_ranks = ranks.loc[ranks["metric"] == "HVreal"].set_index(["task_type", "method"])
        self.assertEqual(len(hv_ranks), 9)
        for group, methods in per_run.items():
            for method, values in methods.items():
                row = hv_ranks.loc[(group, method)]
                self.assertAlmostEqual(row["mean_rank"], np.mean(values))
                self.assertAlmostEqual(row["std_rank"], np.std(values))
                self.assertEqual(row["seeds"], len(values))

    def test_d_best_is_ranked_by_hv_next_to_the_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = {"protocol_version": D_BEST_PROTOCOL_VERSION, "MSEsur_real": None}
            rows = [
                _row("A", opt_seed=1, HVreal=0.9),
                _row("A", opt_seed=2, HVreal=0.3),
                _row(D_BEST_METHOD, opt_seed=1, HVreal=0.5, **reference),
                _row(D_BEST_METHOD, opt_seed=2, HVreal=0.5, **reference),
            ]
            for row in rows[2:]:
                row.pop("MSEpre")
            pd.DataFrame(rows[:2]).to_csv(root / "results_fixture.csv", index=False)
            path = root / "results_d_best.csv"
            pd.DataFrame(rows[2:]).to_csv(path, index=False)
            problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            # A is first in one run and second in the other.
            self.assertEqual(_overall(ranks), {"A": 1.5, D_BEST_METHOD: 1.5})
            self.assertEqual(_overall(ranks, column="std_rank"), {"A": 0.5, D_BEST_METHOD: 0.5})
            # It has no surrogate, so it takes no part in the error metrics.
            self.assertEqual(
                set(problem.loc[problem["method"] == D_BEST_METHOD, "metric"]), {"HVreal"}
            )
            self.assertEqual(
                set(ranks.loc[ranks["method"] == D_BEST_METHOD, "metric"]), {"HVreal"}
            )

            # The re-evaluated D(best) is reported and not ranked.
            pd.DataFrame(
                [dict(row, HVreal_reevaluated=value) for row, value in zip(rows[2:], (0.4, 0.2))]
            ).to_csv(path, index=False)
            problem, ranks_again, _ = summarize(root, root / "reevaluated", write_plots=False)
            reported = problem.loc[problem["metric"] == "HVreal_reevaluated"]
            self.assertEqual(list(reported["method"]), [D_BEST_METHOD])
            self.assertAlmostEqual(float(reported["mean"].iloc[0]), 0.3)
            self.assertEqual(int(reported["runs"].iloc[0]), 2)
            self.assertNotIn("HVreal_reevaluated", set(ranks_again["metric"]))
            self.assertEqual(_overall(ranks_again), _overall(ranks))

            pd.DataFrame(
                [dict(row, protocol_version="d_best_v0") for row in rows[2:]]
            ).to_csv(path, index=False)
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 2 rows"):
                problem, _, _ = summarize(root, root / "stale", write_plots=False)
            self.assertEqual(set(problem["method"]), {"A"})

    def test_old_hv_is_excluded_without_discarding_other_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _row("A", HVreal=0.4),
                # The reference point used before the Off-MOO-Bench one.
                _row("B", HVreal=99.0, hv_reference_point_normalized="[1.1, 1.1]"),
            ]
            pd.DataFrame(rows).to_csv(root / "results_fixture.csv", index=False)
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 1 HV values"):
                problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            # B has no current HV, so A is ranked alone.
            self.assertEqual(_overall(ranks), {"A": 1.0})
            values = problem.set_index(["method", "metric"])["mean"]
            self.assertTrue(pd.isna(values["B", "HVreal"]))
            self.assertEqual(values["B", "MSEsur_real"], 1.0)

    def test_primary_dl_and_generative_columns_are_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # One run folder holds the files of every runner; older exports
            # of the baselines are read from a second folder.
            primary = root / "run"
            baseline = root / "baseline"
            (primary / "results").mkdir(parents=True)
            baseline.mkdir()

            pd.DataFrame(
                [
                    _row(
                        "GPR-RBF + NSGA-II",
                        protocol_version=current_protocol_version(
                            "official_pool", "GPR-RBF + NSGA-II"
                        ),
                        lhs_seed=1,
                        configured_n_gen=100,
                        configured_pop_size=100,
                    )
                ]
            ).to_csv(primary / "results" / "results_gpr_rbf_normal.csv", index=False)
            pd.DataFrame(
                [
                    _row(
                        "End2End-Vallina",
                        protocol_version=dl_protocol_version("End2End-Vallina", "zdt1"),
                        configured_n_gen=100,
                        configured_pop_size=100,
                    )
                ]
            ).to_csv(baseline / "dl_baselines.csv", index=False)
            pd.DataFrame([
                _row(
                    "MultiHead-Vallina",
                    protocol_version=dl_protocol_version("MultiHead-Vallina", "zdt1"),
                    configured_n_gen=100,
                    configured_pop_size=100,
                )
            ]).to_csv(primary / "results" / "results_multihead_vallina.csv", index=False)
            pd.DataFrame(
                [
                    _row(
                        "ParetoFlow",
                        protocol_version=GENERATIVE_PROTOCOL_VERSION,
                        configured_output_size=100,
                    )
                ]
            ).to_csv(baseline / "generative_baselines.csv", index=False)

            problem, ranks, failed = summarize(
                [primary, baseline], root / "summary", write_plots=False
            )

            expected = {
                "GPR-RBF + NSGA-II",
                "End2End-Vallina",
                "MultiHead-Vallina",
                "ParetoFlow",
            }
            self.assertEqual(set(problem["method"]), expected)
            self.assertEqual(set(ranks["method"]), expected)
            self.assertEqual(set(problem["configured_pop_size"]), {100})
            self.assertEqual(set(problem["configured_n_gen"]), {100})
            # offline_seed and lhs_seed name the same run: the four methods
            # with equal HV share the ranks one to four.
            self.assertEqual(set(ranks["seeds"]), {1})
            self.assertEqual(_overall(ranks), dict.fromkeys(expected, 2.5))
            self.assertTrue(failed.empty)

    def test_stale_protocol_is_excluded_even_when_it_is_the_last_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "run"
            (results / "results").mkdir(parents=True)
            method = "GPR-RBF + NSGA-II"
            current = current_protocol_version("official_pool", method)
            rows = [
                _row(
                    method,
                    protocol_version=current,
                    lhs_seed=1,
                    configured_n_gen=100,
                    configured_pop_size=100,
                    HVreal=2.0,
                ),
                _row(
                    method,
                    protocol_version="old-mutation-protocol",
                    lhs_seed=1,
                    configured_n_gen=100,
                    configured_pop_size=100,
                    HVreal=99.0,
                ),
            ]
            pd.DataFrame(rows).to_csv(
                results / "results" / "results_gpr_rbf_normal.csv", index=False
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                problem, _, _ = summarize(
                    results, root / "summary", write_plots=False
                )
            hv = problem.loc[problem["metric"] == "HVreal"].iloc[0]
            self.assertEqual((float(hv["mean"]), float(hv["std"]), int(hv["runs"])), (2.0, 0.0, 1))
            self.assertTrue(
                any("Excluded 1 rows" in str(item.message) for item in caught)
            )
            stale = pd.read_csv(
                root / "summary" / "csv" / "stale_protocol_rows.csv"
            )
            self.assertEqual(len(stale), 1)
            inventory = pd.read_csv(
                root / "summary" / "csv" / "protocol_inventory.csv"
            )
            self.assertEqual(int(inventory.iloc[0]["identity_count"]), 2)


class ConfigurationTests(unittest.TestCase):
    """No statistic mixes two configurations of one method."""

    METHOD = "End2End-Vallina"

    def _rows(self, configuration, runs):
        return [
            _row(
                self.METHOD, protocol_version=dl_protocol_version(self.METHOD, "zdt1"),
                configuration_hash=configuration, configured_n_gen=100,
                configured_pop_size=100, opt_seed=seed, HVreal=value,
            )
            for seed, value in runs
        ]

    def test_only_the_configuration_in_use_is_summarized(self):
        rows = [
            # An earlier configuration finished three runs ...
            *self._rows("earlier", [(1, 9.0), (2, 9.0), (3, 9.0)]),
            # ... and the one in use has finished two of them so far.
            *self._rows("in-use", [(1, 1.0), (2, 3.0)]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(rows).to_csv(root / "results_end2end_vallina.csv", index=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            # Run 3 exists under the earlier configuration only.  It is left
            # out, not averaged with the two runs of the configuration in use.
            hv = problem.loc[problem["metric"] == "HVreal"].iloc[0]
            self.assertEqual((float(hv["mean"]), float(hv["std"]), int(hv["runs"])), (2.0, 1.0, 2))
            self.assertEqual(_overall(ranks, column="seeds"), {self.METHOD: 2})
            self.assertTrue(any(
                "Excluded 3 rows of a configuration" in str(item.message) for item in caught
            ))
            superseded = pd.read_csv(
                root / "summary" / "csv" / "superseded_configuration_rows.csv"
            )
            self.assertEqual(superseded["configuration_hash"].tolist(), ["earlier"] * 3)
            self.assertEqual(sorted(superseded["opt_seed"]), [1, 2, 3])

    def test_one_configuration_is_summarized_whole(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            name = "results_end2end_vallina.csv"
            pd.DataFrame(self._rows("same", [(1, 1.0)])).to_csv(first / name, index=False)
            pd.DataFrame(self._rows("same", [(2, 3.0)])).to_csv(second / name, index=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                problem, _, _ = summarize([first, second], root / "summary", write_plots=False)
            hv = problem.loc[problem["metric"] == "HVreal"].iloc[0]
            self.assertEqual((float(hv["mean"]), int(hv["runs"])), (2.0, 2))
            self.assertFalse([item for item in caught if "configuration" in str(item.message)])
            superseded = root / "summary" / "csv" / "superseded_configuration_rows.csv"
            self.assertEqual(len(pd.read_csv(superseded)), 0)

    def test_files_that_end_with_different_configurations_are_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first", root / "second"
            first.mkdir()
            second.mkdir()
            name = "results_end2end_vallina.csv"
            pd.DataFrame(self._rows("one", [(1, 1.0)])).to_csv(first / name, index=False)
            pd.DataFrame(self._rows("other", [(2, 3.0)])).to_csv(second / name, index=False)
            # Nothing says which of the two files was written last.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with self.assertRaisesRegex(ValueError, f"configurations of {self.METHOD}"):
                    summarize([first, second], root / "summary", write_plots=False)


if __name__ == "__main__":
    unittest.main()
