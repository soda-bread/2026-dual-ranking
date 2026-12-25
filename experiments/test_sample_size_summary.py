from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd

from experiments.sample_size_summary import summarize
from experiments.sample_size_common import current_protocol_version
from experiments.DL_MOBO_baseline.core import current_protocol_version as dl_protocol_version
from experiments.generative_baseline import (
    PROTOCOL_VERSION as GENERATIVE_PROTOCOL_VERSION,
)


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
        "hv_reference_point_normalized": "[1.1, 1.1]",
        "IGDplus": 1.0,
        "igdplus_reference_source": "problem_pareto_front",
        "status": "success",
    }
    row.update(overrides)
    return row


class CombinedSummaryTests(unittest.TestCase):
    def test_summary_uses_portable_manifest_and_official_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            custom, official = root / "custom", root / "official"
            (custom / "csv").mkdir(parents=True)
            official.mkdir()
            settings = {"ebu_dr": {"n_folds": 2}}
            (custom / "experiment_manifest.json").write_text(json.dumps({
                "config": "/unavailable/config.yaml", "method_settings": settings,
            }))
            method = "GPR-RBF + NSGA-II + EBU-DR"
            primary_row = _row(method, protocol_version=current_protocol_version(
                "official_pool", method, method_settings=settings,
            ))
            primary_row.pop("MSEpre")
            pd.DataFrame([primary_row]).to_csv(custom / "csv" / "results_gpr_rbf_ebu_dr.csv", index=False)
            baseline = "DDMOEA-GAN"
            pd.DataFrame([_row(baseline, protocol_version=current_protocol_version(
                "official_pool", baseline, method_settings={},
            ))]).to_csv(official / "uncertainty_aware_baselines.csv", index=False)

            lhs, problem, _, _ = summarize([custom, official], root / "summary", write_plots=False)
            self.assertEqual(
                {path.name for path in (root / "summary" / "csv").glob("*.csv")},
                {"protocol_inventory.csv", "failed_runs.csv", "stale_protocol_rows.csv"},
            )
            self.assertEqual(set(lhs["method"]), {method, baseline})
            self.assertEqual(problem.loc[problem["metric"] == "MSEpre", "method"].tolist(), [baseline])
            lhs, problem, _, _ = summarize(custom, root / "primary-summary", write_plots=False)
            self.assertNotIn("MSEpre", lhs.columns)
            self.assertEqual(set(problem["metric"]), {"HVreal", "IGDplus", "MSEsur_real"})
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 1 rows"):
                lhs, problem, ranks, _ = summarize(
                    custom, root / "stale", write_plots=False, method_settings={},
                )
            self.assertTrue(lhs.empty and problem.empty and ranks.empty)

    def test_igd_ranks_use_only_shared_seed_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _row("A", opt_seed=1, IGDplus=0.1),
                _row("B", opt_seed=2, IGDplus=0.5),
            ]
            path = root / "results_fixture.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            _, _, ranks, _ = summarize(root, root / "disjoint", write_plots=False)
            self.assertNotIn("IGDplus", set(ranks["metric"]))

            rows.extend([_row("A", opt_seed=3, IGDplus=0.8), _row("B", opt_seed=3, IGDplus=0.6)])
            pd.DataFrame(rows).to_csv(path, index=False)
            _, _, ranks, _ = summarize(root, root / "paired", write_plots=False)
            igd_ranks = ranks.loc[ranks["metric"] == "IGDplus"].set_index("method")["average_rank"]
            self.assertEqual(igd_ranks.to_dict(), {"A": 2.0, "B": 1.0})

    def test_old_hv_is_excluded_without_discarding_other_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _row("A", HVreal=0.4),
                _row("B", HVreal=99.0, hv_reference_point_normalized="[1.0, 1.0]"),
            ]
            pd.DataFrame(rows).to_csv(root / "results_fixture.csv", index=False)
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 1 HV values"):
                _, problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            self.assertNotIn("HVreal", set(ranks["metric"]))
            values = problem.set_index(["method", "metric"])["overall_mean"]
            self.assertTrue(pd.isna(values["B", "HVreal"]))
            self.assertEqual(values["B", "IGDplus"], 1.0)

    def test_primary_dl_and_generative_columns_are_merged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary = root / "primary"
            baseline = root / "baseline"
            (primary / "csv").mkdir(parents=True)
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
            ).to_csv(primary / "csv" / "exp1_results.csv", index=False)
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
            pd.DataFrame(
                [
                    _row(
                        "ParetoFlow",
                        protocol_version=GENERATIVE_PROTOCOL_VERSION,
                        configured_output_size=100,
                    )
                ]
            ).to_csv(baseline / "generative_baselines.csv", index=False)

            lhs, problem, ranks, failed = summarize(
                [primary, baseline], root / "summary", write_plots=False
            )

            expected = {
                "GPR-RBF + NSGA-II",
                "End2End-Vallina",
                "ParetoFlow",
            }
            self.assertEqual(set(lhs["method"]), expected)
            self.assertEqual(set(problem["method"]), expected)
            self.assertEqual(set(ranks["method"]), expected)
            self.assertEqual(set(lhs["configured_pop_size"]), {100})
            self.assertEqual(set(lhs["configured_n_gen"]), {100})
            self.assertEqual(set(lhs["lhs_seed"]), {1})
            self.assertTrue(failed.empty)

    def test_stale_protocol_is_excluded_even_when_it_is_the_last_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            (results / "csv").mkdir(parents=True)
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
                results / "csv" / "exp1_results.csv", index=False
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lhs, _, _, _ = summarize(
                    results, root / "summary", write_plots=False
                )
            self.assertEqual(float(lhs.iloc[0]["HVreal_opt_mean"]), 2.0)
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


if __name__ == "__main__":
    unittest.main()
