"""Regression tests for the main runner's resume policy."""

from __future__ import annotations

import unittest
import csv
import json
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import run_all, sample_size_common
from experiments.sample_size_common import (
    PRIMARY_RUN_PROTOCOL_VERSION,
    RESULT_FIELDS,
    append_rows,
    current_protocol_version,
    reconcile_result_csvs,
)
from src.problem_specs import get_nadir_point


def _reference_fields(problem):
    """Bounds that put the nadir point at one, and the 2.2 reference they imply."""
    nadir = get_nadir_point(problem)
    return {
        "objective_min": json.dumps((nadir - 1.0).tolist()),
        "objective_max": json.dumps(nadir.tolist()),
        "hv_reference_point_normalized": json.dumps([2.2] * len(nadir)),
    }


def _fake_qr_method_run(
    prepared,
    output_dir,
    problem,
    size,
    offline_seed,
    spec,
    seeds,
    n_gen,
    pop_size,
    dataset_source="lhs",
    survival_bundle=None,
):
    del (
        prepared,
        output_dir,
        problem,
        size,
        offline_seed,
        n_gen,
        pop_size,
        dataset_source,
        survival_bundle,
    )
    return [
        {"method": spec.name, "opt_seed": int(seed), "pid": os.getpid()}
        for seed in seeds
    ], ()


class MainRunnerResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive_dir = Path(directory.name)

    def _attach_candidate(self, args, row):
        args.output_dir = self.archive_dir
        row.setdefault("offline_seed", row["lhs_seed"])
        row["candidate_file"] = sample_size_common._save_candidate_archive(
            args.output_dir, row,
            {"X": np.zeros((1, 1)), "F_real": np.zeros((1, 2)), "F_surrogate": np.ones((1, 2))},
        )

    @staticmethod
    def _args():
        return SimpleNamespace(
            output_dir=Path("unused"),
            resume=True,
            retry_failed=False,
            dataset_source="official_pool",
            n_gen=100,
            pop_size=100,
            problems=["zdt1"],
            train_sizes=[50],
            lhs_seeds=[1],
            methods=["TGPR-MO"],
            opt_seeds=[1],
        )

    @staticmethod
    def _row(status):
        return {
            "dataset_source": "official_pool",
            "protocol_version": current_protocol_version(
                "official_pool", "TGPR-MO"
            ),
            "configured_n_gen": 100,
            "configured_pop_size": 100,
            "problem": "zdt1",
            "method": "TGPR-MO",
            "training_size": 50,
            "lhs_seed": 1,
            "opt_seed": 1,
            "MSEpre": 1.0,
            "MSEsur_real": 1.0,
            "HVreal": 1.0,
            "HVreal_75th": 0.8,
            "HVreal_50th": 0.6,
            **_reference_fields("zdt1"),
            "status": status,
        }

    def test_resume_retries_failed_row_without_retry_flag(self):
        with patch.object(run_all, "read_result_rows", return_value=[self._row("failed")]):
            groups, skipped = run_all.build_plan(self._args())

        self.assertEqual(skipped, 0)
        self.assertEqual(groups, [("zdt1", 50, 1, "TGPR-MO", (1,))])

    def test_resume_still_skips_successful_row(self):
        with patch.object(run_all, "read_result_rows", return_value=[self._row("success")]):
            groups, skipped = run_all.build_plan(self._args())

        self.assertEqual(skipped, 1)
        self.assertEqual(groups, [])

    def test_discrete_baseline_results_require_candidate_archive_for_resume(self):
        args = self._args()
        args.output_dir = self.archive_dir
        args.problems = ["bitsp20"]
        row = dict(self._row("success"), problem="bitsp20", **_reference_fields("bitsp20"))
        row["protocol_version"] = current_protocol_version("official_pool", "TGPR-MO", "bitsp20")
        append_rows(args.output_dir, [row])
        self.assertTrue((args.output_dir / "results_tgpr_mo.csv").is_file())
        self.assertEqual(run_all.build_plan(args)[1], 0)

        self._attach_candidate(args, row)
        append_rows(args.output_dir, [row])
        self.assertEqual(run_all.build_plan(args), ([], 1))

    def test_legacy_baseline_csv_moves_to_the_shared_output_directory(self):
        row = self._row("success")
        csv_dir = self.archive_dir / "csv"
        csv_dir.mkdir()
        with (csv_dir / "exp1_results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, RESULT_FIELDS)
            writer.writeheader()
            writer.writerow(row)
        reconcile_result_csvs(self.archive_dir)
        path = self.archive_dir / "results_tgpr_mo.csv"
        self.assertTrue(path.is_file())
        self.assertEqual(len(run_all.read_result_rows(self.archive_dir)), 1)
        args = self._args()
        args.output_dir = self.archive_dir
        self.assertEqual(run_all.build_plan(args), ([], 1))

    def test_main_returns_failure_when_a_saved_run_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            method = "GPR-RBF + NSGA-II"
            success = dict(self._row("success"), method=method, protocol_version=current_protocol_version(
                "official_pool", method, "zdt1",
            ))
            failed = dict(success, opt_seed=2, status="failed", error_message="example error")
            with (
                patch.object(run_all, "configure_method_settings"),
                patch.object(run_all, "_execute_primary_family", return_value=([success, failed], ())),
            ):
                status = run_all.main([
                    "--config", str(Path(run_all.__file__).with_name("config_official_pool.yaml")),
                    "--problems", "zdt1", "--methods", method, "--train-sizes", "50",
                    "--offline-seeds", "1", "--opt-seeds", "1,2", "--max-workers", "1",
                    "--output-dir", str(root / "run"), "--subset-cache-dir", str(root / "subsets"),
                ])
            self.assertEqual(status, 1)
            self.assertEqual([row["status"] for row in run_all.read_result_rows(root / "run")], ["success", "failed"])
            self.assertEqual(
                {path.name for path in (root / "run" / "csv").glob("*.csv")},
                {
                    "results_gpr_rbf_normal.csv",
                    "protocol_inventory.csv",
                    "failed_runs.csv",
                    "stale_protocol_rows.csv",
                },
            )

    def test_dr_resume_distinguishes_quantiles(self):
        args = self._args()
        method = "GPR-RBF + NSGA-II + DR"
        args.methods = [method]
        old = dict(self._row("success"), method=method, protocol_version=current_protocol_version(
            "official_pool", method, "zdt1", method_settings={"dr_quantile": 0.80},
        ))
        self._attach_candidate(args, old)
        with (
            patch.object(run_all, "read_result_rows", return_value=[old]),
            patch.object(sample_size_common, "_root_config", {"dr_quantile": 0.95}),
        ):
            self.assertEqual(run_all.build_plan(args), ([("zdt1", 50, 1, method, (1,))], 0))
            old["protocol_version"] = current_protocol_version("official_pool", method, "zdt1")
            self.assertEqual(run_all.build_plan(args), ([], 1))

    def test_hv_reference_update_can_replace_a_legacy_success(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self._args()
            args.output_dir = Path(directory)
            current = self._row("success")
            # The reference point used before the Off-MOO-Bench one.
            old = dict(current, hv_reference_point_normalized="[1.1, 1.1]")
            self.assertEqual(append_rows(args.output_dir, [old]), 1)
            self.assertEqual(run_all.build_plan(args)[1], 0)
            self.assertEqual(append_rows(args.output_dir, [current]), 1)
            self.assertEqual(append_rows(args.output_dir, [old, current]), 0)
            self.assertEqual(run_all.build_plan(args), ([], 1))

    def test_resume_checks_the_reference_against_the_recorded_bounds(self):
        args = self._args()
        args.problems = ["vlmop3"]
        row = dict(self._row("success"), problem="vlmop3", **_reference_fields("vlmop3"))
        with patch.object(run_all, "read_result_rows", return_value=[row]):
            self.assertEqual(run_all.build_plan(args), ([], 1))
        # Other bounds move the normalized nadir point, so 2.2 is no longer its reference.
        row["objective_max"] = json.dumps((get_nadir_point("vlmop3") + 1.0).tolist())
        with patch.object(run_all, "read_result_rows", return_value=[row]):
            self.assertEqual(run_all.build_plan(args)[1], 0)

    def test_ebu_only_supports_all_sizes_and_ten_optimization_seeds(self):
        from experiments.method_registry import EBU_ONLY_METHODS

        args = self._args()
        args.methods = list(EBU_ONLY_METHODS)
        args.train_sizes = [50, 100, 200, 400, 1000]
        args.opt_seeds = list(range(1, 11))
        with patch.object(run_all, "read_result_rows", return_value=[]):
            groups, skipped = run_all.build_plan(args)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(groups), 20)
        self.assertEqual(sum(len(group[-1]) for group in groups), 200)
        self.assertTrue(all(group[-1] == tuple(range(1, 11)) for group in groups))

    def test_resume_preserves_existing_success_and_adds_only_new_ablation(self):
        args = self._args()
        args.methods = ["GPR-RBF + NSGA-II + EBU-DR", "GPR-RBF + NSGA-II + EBU-only"]
        row = self._row("success")
        row["method"] = args.methods[0]
        row["protocol_version"] = current_protocol_version("official_pool", row["method"])
        self._attach_candidate(args, row)
        with patch.object(run_all, "read_result_rows", return_value=[row]):
            groups, skipped = run_all.build_plan(args)
        self.assertEqual(skipped, 1)
        self.assertEqual(groups, [("zdt1", 50, 1, args.methods[1], (1,))])

    def test_resume_backfills_missing_primary_archive(self):
        args = self._args()
        args.output_dir = self.archive_dir
        method = "GPR-RBF + NSGA-II"
        args.methods = [method]
        old = dict(self._row("success"), method=method,
                   protocol_version=current_protocol_version("official_pool", method))
        old.pop("MSEpre")
        self.assertEqual(append_rows(args.output_dir, [old]), 1)
        self.assertNotIn("MSEpre", run_all.read_result_rows(args.output_dir)[0])
        self.assertEqual(run_all.build_plan(args), ([("zdt1", 50, 1, method, (1,))], 0))
        current = dict(old)
        self._attach_candidate(args, current)
        self.assertEqual(append_rows(args.output_dir, [current]), 1)
        self.assertEqual(run_all.build_plan(args), ([], 1))
        with np.load(args.output_dir / current["candidate_file"], allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), {"X", "F_real", "F_surrogate"})
        (args.output_dir / current["candidate_file"]).unlink()
        self.assertEqual(run_all.build_plan(args), ([("zdt1", 50, 1, method, (1,))], 0))

    def test_resume_uses_only_current_primary_code_results(self):
        args = self._args()
        method = "GPR-RBF + NSGA-II"
        args.methods = [method]
        args.opt_seeds = [1, 2]
        version = current_protocol_version("official_pool", method, "zdt1")
        old = dict(self._row("success"), method=method,
                   protocol_version=version.replace(f"+{PRIMARY_RUN_PROTOCOL_VERSION}", ""))
        current = dict(old, opt_seed=2, protocol_version=version)
        current.pop("MSEpre")
        for row in (old, current):
            self._attach_candidate(args, row)
        self.assertEqual(append_rows(args.output_dir, [old, current]), 2)
        self.assertEqual(run_all.build_plan(args), ([("zdt1", 50, 1, method, (1,))], 1))

    def test_paired_resume_requires_one_fit_for_the_entire_family_cell(self):
        args = self._args()
        args.paired_resume = True
        args.methods = ["GPR-RBF + NSGA-II + EBU-DR", "GPR-RBF + NSGA-II + EBU-only"]
        rows = [
            dict(self._row("success"), method=method, surrogate_fit_id=f"fit-{index}",
                 protocol_version=current_protocol_version("official_pool", method))
            for index, method in enumerate(args.methods)
        ]
        for row in rows:
            self._attach_candidate(args, row)
        with patch.object(run_all, "read_result_rows", return_value=rows):
            groups, skipped = run_all.build_plan(args)
            self.assertEqual((len(groups), skipped), (2, 0))
            rows[1]["surrogate_fit_id"] = rows[0]["surrogate_fit_id"]
            self.assertEqual(run_all.build_plan(args), ([], 2))

    def test_paired_resume_replaces_the_previous_success(self):
        method = "QR + NSGA-III + EBU-DR"
        old = dict(
            self._row("success"), method=method, surrogate_fit_id="old",
            protocol_version=current_protocol_version("official_pool", method),
        )
        new = dict(old, surrogate_fit_id="new", HVreal=2)
        failed = dict(old, surrogate_fit_id="failed-fit", status="failed")
        self.assertEqual(append_rows(self.archive_dir, [old]), 1)
        self.assertEqual(append_rows(self.archive_dir, [failed], replace_paired=True), 0)
        self.assertEqual(append_rows(self.archive_dir, [new], replace_paired=True), 1)
        self.assertEqual(append_rows(self.archive_dir, [new], replace_paired=True), 0)
        rows = run_all.read_result_rows(self.archive_dir)
        self.assertEqual([(row["surrogate_fit_id"], row["HVreal"]) for row in rows], [("new", "2")])

    def test_reconcile_removes_historical_paired_duplicates(self):
        method = "QR + NSGA-III + EBU-DR"
        old = dict(
            self._row("success"), method=method, surrogate_fit_id="old",
            protocol_version=current_protocol_version("official_pool", method),
        )
        append_rows(self.archive_dir, [old])
        path = self.archive_dir / "csv/results_qr_nsga_iii_ebu_dr.csv"
        with path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=RESULT_FIELDS).writerow(dict(old, surrogate_fit_id="new"))
        reconcile_result_csvs(self.archive_dir)
        rows = run_all.read_result_rows(self.archive_dir)
        self.assertEqual([row["surrogate_fit_id"] for row in rows], ["new"])

    def test_reconcile_keeps_only_current_protocol_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            csv_dir = output_dir / "csv"
            csv_dir.mkdir()
            current = self._row("success")
            current["method"] = "GPR-RBF + NSGA-II"
            current["protocol_version"] = current_protocol_version(
                "official_pool", current["method"]
            )
            old = dict(current, protocol_version="old-rank-and-crowd-protocol")
            path = csv_dir / "exp1_results.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
                writer.writeheader()
                writer.writerow({name: old.get(name, "") for name in RESULT_FIELDS})
                writer.writerow(
                    {name: current.get(name, "") for name in RESULT_FIELDS}
                )

            reconcile_result_csvs(output_dir)

            split_path = csv_dir / "results_gpr_rbf_normal.csv"
            with split_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["MSEpre"]), 1.0)
            self.assertEqual(
                rows[0]["protocol_version"], current["protocol_version"]
            )

    def test_primary_categories_use_surrogate_category_csvs(self):
        methods = (
            "GPR-RBF + NSGA-II",
            "GPR-RBF + NSGA-II + DR",
            "GPR-RBF + NSGA-II + EBU-DR",
            "GPR-RBF + NSGA-II + EBU-only",
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            rows = []
            for method in methods:
                row = self._row("success")
                row["method"] = method
                row["protocol_version"] = current_protocol_version(
                    "official_pool", method
                )
                rows.append(row)
            append_rows(output_dir, rows)

            csv_dir = output_dir / "csv"
            self.assertEqual(
                {path.name for path in csv_dir.glob("*_results.csv")},
                set(),
            )
            expected = {
                "results_gpr_rbf_normal.csv",
                "results_gpr_rbf_dr.csv",
                "results_gpr_rbf_ebu_dr.csv",
                "results_gpr_rbf_ebu_only.csv",
            }
            self.assertEqual(
                {path.name for path in csv_dir.glob("results_*.csv")},
                expected,
            )
            for filename in expected:
                with (csv_dir / filename).open(
                    newline="", encoding="utf-8"
                ) as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), 1)


class MixedProblemPlanTests(unittest.TestCase):
    def test_the_four_ranking_variants_run_on_discrete_problems(self):
        for method in (
            "GPR-RBF + NSGA-II", "QR + NSGA-II + DR", "BNN + NSGA-II + EBU-DR",
            "GPR-Matern + NSGA-II + EBU-only", "Prob-RVEA",
        ):
            with self.subTest(method=method):
                self.assertTrue(run_all.method_supports_problem(method, "bitsp20"))
        self.assertFalse(run_all.method_supports_problem("TabPFN + NSGA-II", "bitsp20"))
        self.assertTrue(run_all.method_supports_problem("TabPFN + NSGA-II", "zdt1"))

    def test_one_plan_holds_continuous_and_discrete_problems(self):
        with tempfile.TemporaryDirectory() as directory:
            common = [
                "--config", str(Path(run_all.__file__).with_name("config_official_pool.yaml")),
                "--dataset-source", "official_pool", "--train-sizes", "50",
                "--offline-seeds", "1", "--opt-seeds", "1,2", "--output-dir", directory,
                "--no-resume", "--dry-run",
            ]
            methods = "GPR-RBF + NSGA-II,GPR-RBF + NSGA-II + DR,TabPFN + NSGA-II"
            args = run_all.parse_args([*common, "--problems", "zdt1,BiTSP20", "--methods", methods])
            groups, skipped = run_all.build_plan(args)
            self.assertEqual(skipped, 0)
            planned = {(problem, method) for problem, _, _, method, _ in groups}
            self.assertEqual(
                planned,
                {
                    ("zdt1", "GPR-RBF + NSGA-II"), ("zdt1", "GPR-RBF + NSGA-II + DR"),
                    ("zdt1", "TabPFN + NSGA-II"),
                    ("bitsp20", "GPR-RBF + NSGA-II"), ("bitsp20", "GPR-RBF + NSGA-II + DR"),
                },
            )
            # A method that fits none of the requested problems is still an error.
            with self.assertRaises(SystemExit):
                run_all.parse_args([*common, "--problems", "bitsp20", "--methods", "TabPFN + NSGA-II"])
            # The discrete entry runs the same four variants as the unified one.
            discrete = run_all.parse_args(common, discrete_benchmark=True)
            self.assertEqual(discrete.methods, list(run_all.DISCRETE_PRIMARY_METHODS))
            self.assertEqual(len(discrete.methods), 16)


class SharedSurrogateSchedulingTests(unittest.TestCase):
    METHODS = (
        "GPR-RBF + NSGA-II",
        "GPR-RBF + NSGA-II + DR",
        "GPR-RBF + NSGA-II + EBU-DR",
        "GPR-RBF + NSGA-II + EBU-only",
    )

    def test_qr_auto_layout_uses_one_group_on_288_gib_server(self):
        args = SimpleNamespace(
            max_workers=70,
            qr_max_workers=None,
            qr_optimization_workers=None,
        )
        config = {
            "qr_max_workers": "auto",
            "qr_optimization_workers": "auto",
            "qr_memory_gb_per_group": 160,
            "qr_memory_reserve_gb": 32,
            "qr_max_group_cap": 2,
            "qr_max_fit_cpus": 8,
        }
        parser = SimpleNamespace(error=lambda message: self.fail(message))

        with patch.object(
            run_all, "_allocated_memory_gib", return_value=288.0
        ):
            run_all._resolve_qr_parallelism(args, config, parser)

        self.assertEqual(args.qr_max_workers, 1)
        self.assertEqual(args.qr_optimization_workers, 40)
        self.assertEqual(args.qr_fit_cpus, 8)
        self.assertEqual(config["qr_max_workers"], 1)
        self.assertEqual(config["qr_optimization_workers"], 40)

    def test_qr_auto_layout_uses_two_groups_when_memory_is_sufficient(self):
        args = SimpleNamespace(
            max_workers=70,
            qr_max_workers=None,
            qr_optimization_workers=None,
        )
        config = {
            "qr_max_workers": "auto",
            "qr_optimization_workers": "auto",
            "qr_memory_gb_per_group": 160,
            "qr_memory_reserve_gb": 32,
            "qr_max_group_cap": 2,
            "qr_max_fit_cpus": 8,
        }
        parser = SimpleNamespace(error=lambda message: self.fail(message))

        with patch.object(
            run_all, "_allocated_memory_gib", return_value=512.0
        ):
            run_all._resolve_qr_parallelism(args, config, parser)

        self.assertEqual(args.qr_max_workers, 2)
        self.assertEqual(args.qr_optimization_workers, 35)
        self.assertEqual(args.qr_fit_cpus, 8)

    def test_qr_oof_parallelism_respects_cpu_and_memory_budgets(self):
        parser = SimpleNamespace(error=lambda message: self.fail(message))
        for memory, cpus, expected in ((None, 60, 1), (288, 60, 1), (384, 60, 2), (384, 8, 1)):
            with self.subTest(memory=memory, cpus=cpus):
                args = SimpleNamespace(
                    max_workers=cpus, qr_max_workers=1, qr_optimization_workers=None, qr_oof_workers=2,
                )
                config = {"qr_max_fit_cpus": 8}
                with patch.object(run_all, "_allocated_memory_gib", return_value=memory):
                    run_all._resolve_qr_parallelism(args, config, parser)
                self.assertEqual(args.qr_oof_workers, expected)
                self.assertEqual(config["qr_oof_workers"], expected)

    def test_qr_pipeline_reserves_cpus_for_fitting_and_caps_optimization(self):
        parser = SimpleNamespace(error=lambda message: self.fail(message))
        for cpus, optimizers in ((60, 40), (40, 32)):
            with self.subTest(cpus=cpus):
                args = SimpleNamespace(
                    max_workers=cpus, qr_max_workers=None, qr_optimization_workers=None, qr_pipeline=True,
                )
                with patch.object(run_all, "_allocated_memory_gib", return_value=384):
                    run_all._resolve_qr_parallelism(args, {"qr_max_fit_cpus": 8}, parser)
                self.assertEqual(args.qr_max_workers, 2)
                self.assertEqual(args.qr_optimization_workers, optimizers)
                self.assertEqual(args.qr_fit_cpus, 8)

    def test_qr_pipeline_allows_low_or_unknown_memory(self):
        parser = SimpleNamespace(error=lambda message: self.fail(message))
        for memory in (288, None):
            with self.subTest(memory=memory):
                args = SimpleNamespace(
                    max_workers=60, qr_max_workers=None, qr_optimization_workers=40,
                    qr_oof_workers=2, qr_pipeline=True,
                )
                with patch.object(run_all, "_allocated_memory_gib", return_value=memory):
                    run_all._resolve_qr_parallelism(args, {"qr_max_fit_cpus": 8}, parser)
                self.assertEqual(args.qr_max_workers, 2)
                self.assertEqual(args.qr_optimization_workers, 40)
                self.assertEqual(args.qr_fit_cpus, 8)
                self.assertEqual(args.qr_oof_workers, 1)

    @staticmethod
    def _payload(method, seeds):
        return (
            "results",
            "zdt1",
            100,
            6,
            method,
            tuple(seeds),
            100,
            100,
            "official_pool",
            "subsets",
            (50, 100, 200, 400, 1000),
            {},
        )

    def test_four_categories_become_one_family_worker_group(self):
        args = SimpleNamespace(
            methods=list(reversed(self.METHODS)),
            max_workers=72,
            tabpfn_max_workers=5,
            qr_max_workers=2,
        )
        payloads = [
            self._payload(method, range(1, 11)) for method in self.METHODS
        ]
        stages = run_all.build_execution_stages(args, payloads)
        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0]["kind"], "family")
        self.assertEqual(stages[0]["name"], "gpr_rbf")
        self.assertEqual(len(stages[0]["payloads"]), 1)
        method_opt_seeds = stages[0]["payloads"][0][5]
        self.assertEqual(
            tuple(method for method, _ in method_opt_seeds),
            self.METHODS,
        )
        self.assertTrue(all(seeds == tuple(range(1, 11)) for _, seeds in method_opt_seeds))

    def test_qr_family_caps_resident_groups_at_two(self):
        methods = (
            "QR + NSGA-II",
            "QR + NSGA-II + DR",
            "QR + NSGA-II + EBU-DR",
        )
        args = SimpleNamespace(
            methods=list(methods),
            max_workers=72,
            tabpfn_max_workers=5,
            qr_max_workers=2,
        )
        payloads = [
            self._payload(method, range(1, 11)) for method in methods
        ]

        stages = run_all.build_execution_stages(args, payloads)

        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0]["name"], "qr")
        self.assertEqual(stages[0]["worker_limit"], 2)

    def test_family_group_prepares_surrogate_once(self):
        prepared = {"pair": (object(), object())}

        def method_result(
            prepared_arg,
            output_dir,
            problem,
            size,
            offline_seed,
            spec,
            seeds,
            n_gen,
            pop_size,
            dataset_source="lhs",
        ):
            del (
                prepared_arg,
                output_dir,
                problem,
                size,
                offline_seed,
                seeds,
                n_gen,
                pop_size,
                dataset_source,
            )
            return [{"method": spec.name}], prepared["pair"]

        method_opt_seeds = tuple(
            (method, tuple(range(1, 11))) for method in self.METHODS
        )
        with patch.object(
            sample_size_common,
            "_prepare_predictor_group",
            return_value=prepared,
        ) as prepare, patch.object(
            sample_size_common,
            "_run_prepared_predictor_method",
            side_effect=method_result,
        ) as run_method:
            rows, pair = sample_size_common._run_predictor_family_group(
                Path("unused"),
                "zdt1",
                100,
                6,
                method_opt_seeds,
                100,
                100,
                dataset_source="official_pool",
            )

        prepare.assert_called_once()
        self.assertEqual(run_method.call_count, 4)
        self.assertEqual([row["method"] for row in rows], list(self.METHODS))
        self.assertIs(pair, prepared["pair"])

    @unittest.skipUnless(
        "fork" in mp.get_all_start_methods(),
        "QR shared-memory optimization requires fork",
    )
    def test_qr_fork_queue_writes_one_batch_per_method(self):
        methods = (
            "QR + NSGA-II",
            "QR + NSGA-II + DR",
            "QR + NSGA-II + EBU-DR",
            "QR + NSGA-II + EBU-only",
        )
        method_opt_seeds = (
            (methods[0], (1, 2)),
            (methods[1], (3,)),
            (methods[2], (1, 3, 5)),
            (methods[3], (2, 4)),
        )
        prepared = {
            "pair": (object(), object()),
            "data": {},
        }
        with patch.object(
            sample_size_common,
            "_prepare_predictor_group",
            return_value=prepared,
        ), patch.object(
            sample_size_common,
            "_survival",
            return_value=(object(), 0.0),
        ), patch.object(
            sample_size_common,
            "_run_prepared_predictor_method",
            new=_fake_qr_method_run,
        ), patch.object(sample_size_common, "append_rows") as append:
            rows, pair = (
                sample_size_common._run_qr_predictor_family_group_parallel(
                    Path("unused"),
                    "zdt1",
                    50,
                    1,
                    method_opt_seeds,
                    2,
                    10,
                    dataset_source="official_pool",
                    append_completed=True,
                    optimization_workers=3,
                )
            )

        self.assertIs(pair, prepared["pair"])
        self.assertEqual(
            [(row["method"], row["opt_seed"]) for row in rows],
            [
                (method, seed)
                for method, seeds in method_opt_seeds
                for seed in seeds
            ],
        )
        self.assertTrue(all(row["pid"] != os.getpid() for row in rows))
        self.assertCountEqual(
            [
                [(row["method"], row["opt_seed"]) for row in call.args[1]]
                for call in append.call_args_list
            ],
            [[(method, seed) for seed in seeds] for method, seeds in method_opt_seeds],
        )


    @unittest.skipUnless("fork" in mp.get_all_start_methods(), "QR parallel optimization requires fork")
    def test_qr_fork_child_exit_reports_failure_and_keeps_saved_batches(self):
        methods = (("QR + NSGA-II", (1,)), ("QR + NSGA-III + EBU-DR", (1,)))
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            saved = output_dir / "saved"

            def run_with_exit(*args, **kwargs):
                method = args[5].name
                if method == methods[1][0]:
                    deadline = time.monotonic() + 5
                    while not saved.exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    os._exit(7)
                return _fake_qr_method_run(*args, **kwargs)

            with (
                patch.object(sample_size_common, "_prepare_predictor_group",
                             return_value={"pair": (), "data": {}}),
                patch.object(sample_size_common, "_survival", return_value=(object(), 0.0)),
                patch.object(sample_size_common, "_run_prepared_predictor_method", new=run_with_exit),
                patch.object(sample_size_common, "append_rows",
                             side_effect=lambda *args, **kwargs: saved.touch()) as append,
            ):
                with self.assertRaises(BrokenProcessPool):
                    sample_size_common.run_predictor_family_group(
                        output_dir, "zdt1", 50, 1, methods, optimization_workers=2,
                    )
            self.assertEqual(append.call_count, 1)
            self.assertEqual(append.call_args.args[1][0]["method"], methods[0][0])
            self.assertIsNone(sample_size_common._QR_FORK_STATE)


if __name__ == "__main__":
    unittest.main()
