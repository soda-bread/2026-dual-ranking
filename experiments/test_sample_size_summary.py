from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd

from experiments.d_best import PROTOCOL_VERSION as D_BEST_PROTOCOL_VERSION
from experiments.method_registry import D_BEST_METHOD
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
        # Bounds that put the ZDT1 nadir point at one; its reference is 2.2 times that.
        "objective_min": "[0.0, 0.0]",
        "objective_max": "[1.0, 7.8250663]",
        "hv_reference_point_normalized": "[2.2, 2.2]",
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
            self.assertEqual(set(problem["metric"]), {"HVreal", "MSEsur_real"})
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 1 rows"):
                lhs, problem, ranks, _ = summarize(
                    custom, root / "stale", write_plots=False, method_settings={},
                )
            self.assertTrue(lhs.empty and problem.empty and ranks.empty)

    def test_hv_ranks_use_only_shared_seed_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                _row("A", opt_seed=1, HVreal=0.9),
                _row("B", opt_seed=2, HVreal=0.1),
            ]
            path = root / "results_fixture.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            _, _, ranks, _ = summarize(root, root / "disjoint", write_plots=False)
            self.assertNotIn("HVreal", set(ranks["metric"]))

            # Over all of its runs A has the larger mean; on the shared seed B wins.
            rows.extend([_row("A", opt_seed=3, HVreal=0.2), _row("B", opt_seed=3, HVreal=0.6)])
            pd.DataFrame(rows).to_csv(path, index=False)
            _, _, ranks, _ = summarize(root, root / "paired", write_plots=False)
            hv_ranks = ranks.loc[ranks["metric"] == "HVreal"].set_index("method")["average_rank"]
            self.assertEqual(hv_ranks.to_dict(), {"A": 2.0, "B": 1.0})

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
            _, problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            hv_ranks = ranks.loc[ranks["metric"] == "HVreal"].set_index("method")["average_rank"]
            self.assertEqual(hv_ranks.to_dict(), {"A": 1.0, D_BEST_METHOD: 2.0})
            # It has no surrogate, so it takes no part in the error metrics.
            self.assertEqual(
                set(problem.loc[problem["method"] == D_BEST_METHOD, "metric"]), {"HVreal"}
            )
            self.assertEqual(
                set(ranks.loc[ranks["method"] == D_BEST_METHOD, "metric"]), {"HVreal"}
            )

            pd.DataFrame(
                [dict(row, protocol_version="d_best_v0") for row in rows[2:]]
            ).to_csv(path, index=False)
            with self.assertWarnsRegex(RuntimeWarning, "Excluded 2 rows"):
                lhs, _, _, _ = summarize(root, root / "stale", write_plots=False)
            self.assertEqual(set(lhs["method"]), {"A"})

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
                _, problem, ranks, _ = summarize(root, root / "summary", write_plots=False)
            self.assertNotIn("HVreal", set(ranks["metric"]))
            values = problem.set_index(["method", "metric"])["overall_mean"]
            self.assertTrue(pd.isna(values["B", "HVreal"]))
            self.assertEqual(values["B", "MSEsur_real"], 1.0)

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
            pd.DataFrame([
                _row(
                    "MultiHead-Vallina",
                    protocol_version=dl_protocol_version("MultiHead-Vallina", "zdt1"),
                    configured_n_gen=100,
                    configured_pop_size=100,
                )
            ]).to_csv(baseline / "results_multihead_vallina.csv", index=False)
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
                "MultiHead-Vallina",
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
