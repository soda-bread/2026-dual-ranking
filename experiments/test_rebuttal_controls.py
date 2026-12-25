"""Regression tests for the randomized control and the paired diagnosis."""

import csv
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.run_rebuttal_controls import (
    DEFAULT_COMBINED_OUTPUT,
    PROTOCOL,
    completed_csv_cells,
    cpu_search_worker_limit,
    dominance_diagnostics,
    group_path,
    method_result_path,
    parse_args,
    pending_path,
    qr_fit_settings,
    qr_search_worker_limit,
    reserve_cpus,
    reusable_combined_cell,
    run_cells,
    shuffled_view,
    worker_limits,
    write_csv,
    write_variant_results,
)


class RebuttalControlTests(unittest.TestCase):
    def test_new_only_uses_the_primary_grid_and_one_native_search(self):
        args, config = parse_args(["--new-only"])
        settings = config["sample_size_ablation"]
        self.assertEqual(args.problems, tuple(config["problem_names"]))
        self.assertEqual(args.train_sizes, tuple(settings["offline_sample_sizes"]))
        self.assertEqual(args.offline_seeds, tuple(settings["offline_seeds"]))
        self.assertEqual(args.opt_seeds, tuple(settings["optimization_seeds"]))
        self.assertEqual(args.n_gen, settings["n_gen"])
        self.assertEqual(args.pop_size, settings["pop_size"])
        self.assertEqual(set(args.families), {"gpr_rbf", "gpr_matern", "qr", "bnn"})
        self.assertEqual(args.primary_variants, ("ebu_only_sort",))
        self.assertEqual(args.output_dir, DEFAULT_COMBINED_OUTPUT / "runs" / "all")
        self.assertEqual(args.results_csv_dir, DEFAULT_COMBINED_OUTPUT / "csv")

    def test_shuffling_preserves_whole_rows_and_is_reproducible(self):
        view = np.arange(30).reshape(10, 3)
        shuffled = shuffled_view(view, 1, 2, 3, 4)
        np.testing.assert_array_equal(shuffled, shuffled_view(view, 1, 2, 3, 4))
        np.testing.assert_array_equal(view, shuffled[np.argsort(shuffled[:, 0])])
        self.assertFalse(np.array_equal(view, shuffled))

    def test_parallel_limits_use_requested_workers_and_qr_memory(self):
        args, config = parse_args([
            "--new-only", "--families", "gpr_rbf,gpr_matern,qr", "--max-workers", "70",
        ])
        with (
            patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "1"}),
            patch.object(os, "sched_getaffinity", return_value={0}, create=True),
            patch("experiments.run_rebuttal_controls.allocated_memory_gib", side_effect=[288, 400]),
        ):
            self.assertEqual(worker_limits(args, config), {"gpr_rbf": 70, "gpr_matern": 70, "qr": 1})
            self.assertEqual(worker_limits(args, config), {"gpr_rbf": 70, "gpr_matern": 70, "qr": 2})

    def test_search_worker_limits_respect_cpu_budget_and_task_count(self):
        args, _ = parse_args(["--new-only", "--families", "qr", "--max-workers", "70"])
        with (
            patch.dict(os.environ, {"SLURM_CPUS_PER_TASK": "1"}),
            patch.object(os, "sched_getaffinity", return_value={0}, create=True),
            patch("experiments.run_rebuttal_controls.mp.get_all_start_methods", return_value=["fork"]),
        ):
            self.assertEqual(cpu_search_worker_limit(args), 50)
            self.assertEqual(qr_search_worker_limit(args, 1), 50)
            self.assertEqual(qr_search_worker_limit(args, 2), 35)
            args.opt_seeds = (1, 2)
            self.assertEqual(cpu_search_worker_limit(args), 10)
            self.assertEqual(qr_search_worker_limit(args, 1), 10)
        with patch("experiments.run_rebuttal_controls.mp.get_all_start_methods", return_value=["spawn"]):
            self.assertEqual(cpu_search_worker_limit(args), 1)
            self.assertEqual(qr_search_worker_limit(args, 1), 1)

    def test_qr_fit_cpus_fit_within_group_budget(self):
        args, config = parse_args(["--new-only", "--families", "qr", "--max-workers", "70"])
        self.assertEqual(qr_fit_settings(args, config, 1)["qr_fit_cpus"], 8)
        self.assertEqual(qr_fit_settings(args, config, 2)["qr_fit_cpus"], 8)
        args.max_workers = 12
        self.assertEqual(qr_fit_settings(args, config, 2)["qr_fit_cpus"], 6)
        config["sample_size_ablation"]["qr_oof_workers"] = 2
        self.assertEqual(qr_fit_settings(args, config, 2), {"qr_fit_cpus": 3, "qr_oof_workers": 2})

    def test_fit_and_search_share_cpu_slots_and_release_after_failure(self):
        available = SimpleNamespace(value=4)
        budget = (available, threading.Condition())
        with patch("experiments.run_rebuttal_controls._CPU_BUDGET", budget):
            with reserve_cpus(1) as fitting:
                self.assertEqual(fitting, 1)
                with self.assertRaisesRegex(RuntimeError, "search failed"):
                    with reserve_cpus(4, minimum=2) as optimizing:
                        self.assertEqual((optimizing, available.value), (3, 0))
                        raise RuntimeError("search failed")
                self.assertEqual(available.value, 3)
            self.assertEqual(available.value, 4)

    def test_resume_checks_expected_seeds_and_recovers_legacy_rows(self):
        args, _ = parse_args(["--new-only", "--opt-seeds", "1,2"])
        cell = ("gpr_rbf", "zdt1", 50, 1)
        fingerprint = "test"
        rows = [
            dict(
                family=cell[0], problem=cell[1], training_size=cell[2], offline_seed=cell[3],
                opt_seed=seed, variant=variant, status="success", surrogate_fit_id="shared",
                protocol_version=f"official_pool+{PROTOCOL}+{fingerprint}",
            )
            for variant in args.variant_result_files for seed in args.opt_seeds
        ]
        with TemporaryDirectory() as tmp:
            group = Path(tmp)
            for name in ("dominance_diagnostics.csv", "oof_diagnostics.csv", "fit_profile.csv"):
                (group / name).touch()
            write_variant_results(group, rows, args.variant_result_files)
            self.assertTrue(reusable_combined_cell(group, args, cell, fingerprint))

            missing_seed = group / args.variant_result_files[rows[0]["variant"]]
            write_csv(missing_seed, [rows[0], rows[0]])
            self.assertFalse(reusable_combined_cell(group, args, cell, fingerprint))

            write_csv(group / "results.csv", rows)
            self.assertTrue(reusable_combined_cell(group, args, cell, fingerprint))
            (group / "results.csv").unlink()
            self.assertTrue(reusable_combined_cell(group, args, cell, fingerprint))

    def test_method_tables_recover_partial_write_and_import_legacy_results(self):
        args, config = parse_args([
            "--new-only", "--families", "gpr_rbf,gpr_matern", "--opt-seeds", "1",
        ])
        cells = [("gpr_rbf", "zdt1", 50, seed) for seed in (1, 2, 3)] + [
            ("gpr_matern", "zdt1", 50, 1), ("gpr_matern", "zdt1", 100, 2),
        ]
        limits = {family: 1 for family in args.families}
        fingerprint = "test"
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            args.results_csv_dir = Path(tmp) / "shared" / "csv"

            def rows(path):
                with path.open(newline="", encoding="utf-8") as source:
                    return list(csv.DictReader(source))

            def checkpoint(cell, path):
                path.mkdir(parents=True)
                identity = dict(
                    family=cell[0], problem=cell[1], training_size=cell[2], offline_seed=cell[3],
                    surrogate_fit_id=f"fit-{cell[0]}-{cell[2]}-{cell[3]}",
                )
                write_variant_results(path, [
                    dict(identity, variant=variant, opt_seed=1, status="success",
                         protocol_version=f"official_pool+{PROTOCOL}+{fingerprint}")
                    for variant in args.variant_result_files
                ], args.variant_result_files)
                for name in ("dominance_diagnostics.csv", "oof_diagnostics.csv", "fit_profile.csv"):
                    write_csv(path / name, [identity])
                return path

            old_rbf = checkpoint(cells[0], output / "old_rbf")
            old_matern = checkpoint(cells[3], output / "old_matern")
            for name in (*args.variant_result_files.values(), "dominance_diagnostics.csv",
                         "oof_diagnostics.csv", "fit_profile.csv"):
                write_csv(output / name, [*rows(old_rbf / name), *rows(old_matern / name)])
            # The last layout kept the same method filenames in each run's csv/.
            prior_method = method_result_path(output / "csv", "gpr_matern", "uncertainty_penalty")
            prior_method.parent.mkdir()
            prior_rows = rows(old_matern / args.variant_result_files["uncertainty_penalty"])
            write_csv(prior_method, [dict(row, retained_column="previous method table") for row in prior_rows])

            checkpoint(cells[1], output / group_path(cells[1]))
            journal = checkpoint(cells[2], pending_path(output, cells[2]))
            variant = "ebu_only_sort"
            name = args.variant_result_files[variant]
            partial = method_result_path(args.results_csv_dir, "gpr_rbf", variant)
            partial.parent.mkdir(parents=True)
            write_csv(partial, [*rows(old_rbf / name), *rows(journal / name)])

            def check_live_tables(family, seeds):
                for variant in args.variant_result_files:
                    result = rows(method_result_path(args.results_csv_dir, family, variant))
                    self.assertEqual([int(row["offline_seed"]) for row in result], seeds)
                    self.assertTrue(all(row["family"] == family and row["variant"] == variant for row in result))

            def execute(_output, _args, cell, _fingerprint):
                self.assertEqual(cell, cells[4])
                check_live_tables("gpr_rbf", [1, 2, 3])
                check_live_tables("gpr_matern", [1])
                return checkpoint(cell, pending_path(output, cell))

            with patch("experiments.run_rebuttal_controls.run_logged_cell", side_effect=execute) as runner:
                completed, failures, progress = run_cells(output, args, config, cells, fingerprint, limits)
                self.assertEqual(runner.call_count, 1)
            self.assertEqual(len(completed), 5)
            self.assertEqual(failures, [])
            self.assertEqual((progress.total, progress.skipped, progress.total_success), (25, 20, 5))
            check_live_tables("gpr_rbf", [1, 2, 3])
            check_live_tables("gpr_matern", [1, 2])
            migrated = method_result_path(args.results_csv_dir, "gpr_matern", "uncertainty_penalty")
            self.assertEqual(rows(migrated)[0]["retained_column"], "previous method table")
            self.assertEqual(len(rows(prior_method)), 1)
            self.assertEqual(len(rows(output / "fit_profile.csv")), 5)
            self.assertEqual(list((output / ".pending").iterdir()), [])
            with patch("experiments.run_rebuttal_controls.run_logged_cell") as runner:
                completed, failures, progress = run_cells(output, args, config, cells, fingerprint, limits)
                runner.assert_not_called()
            self.assertEqual(len(completed), 5)
            self.assertEqual(failures, [])
            self.assertEqual((progress.processed, progress.skipped, progress.total_success), (25, 25, 0))
            check_live_tables("gpr_rbf", [1, 2, 3])
            check_live_tables("gpr_matern", [1, 2])

    def test_diagnostics_count_removed_true_and_false_dominance(self):
        raw = np.array([[0, 0], [1, 1], [2, 2], [2, 2]])
        adjusted = np.array([[3, 0], [1, 1], [2, 2], [3, 3]])
        truth = np.array([[1, 0], [0, 1], [2, 2], [3, 3]])
        valid = np.ones(4, dtype=bool)
        result, = dominance_diagnostics(
            raw, {"hybrid": np.column_stack((raw, adjusted))}, truth, valid,
        )
        self.assertEqual(result["removed_false_edges"], 1)
        self.assertEqual(result["removed_true_edges"], 1)
        self.assertEqual(result["added_true_edges"], 1)
        self.assertEqual(result["added_false_edges"], 0)
        self.assertEqual(result["first_front_size"], 2)
        self.assertEqual(result["number_of_fronts"], 3)
        self.assertEqual(
            sum(result[key] for key in (
                "true_positive", "false_positive", "false_negative", "true_negative",
            )),
            result["directed_pairs"],
        )

    def test_shared_resume_preserves_another_problem_during_recovery(self):
        args, _ = parse_args(["--new-only", "--families", "gpr_rbf", "--opt-seeds", "1,2"])
        family = "gpr_rbf"
        current = (family, "zdt1", 50, 1)
        other = (family, "zdt2", 50, 1)
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            args.results_csv_dir = output

            def result(problem, variant, opt_seed):
                return dict(
                    family=family, problem=problem, training_size=50, offline_seed=1,
                    variant=variant, opt_seed=opt_seed, status="success",
                    surrogate_fit_id=f"fit-{problem}", result_settings_id=args.result_settings_id,
                )

            for variant in args.variant_result_files:
                rows = [result("zdt2", variant, seed) for seed in args.opt_seeds]
                if variant == "ebu_only_sort":
                    rows.append(result("zdt1", variant, 1))
                write_csv(method_result_path(output, family, variant), rows)

            self.assertEqual(completed_csv_cells(output, args, [current], "a", args.result_settings_id, set()), set())
            self.assertEqual(completed_csv_cells(output, args, [other], "b", args.result_settings_id, set()), {other})
            for variant in args.variant_result_files:
                path = method_result_path(output, family, variant)
                with path.open(newline="", encoding="utf-8") as source:
                    self.assertEqual([row["problem"] for row in csv.DictReader(source)], ["zdt2", "zdt2"])


if __name__ == "__main__":
    unittest.main()
