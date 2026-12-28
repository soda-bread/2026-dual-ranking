from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_all_methods, run_baselines
from experiments import run_primary_methods
from experiments import project_environment, result_recording
from experiments.project_environment import PROJECT_PYTHON
from experiments.method_registry import D_BEST_METHOD
from src.problem_specs import (
    DISCRETE_BENCHMARK_PROBLEMS,
    DISCRETE_DEFAULT_PROBLEMS,
    get_nadir_point,
)


class UnifiedDispatcherTest(unittest.TestCase):
    def test_molecule_dependencies_follow_problem_selection(self):
        self.assertFalse(project_environment._includes_molecule(None))
        self.assertTrue(project_environment._includes_molecule("zdt1,molecule"))
        self.assertFalse(project_environment._includes_molecule("zdt1,re21"))

    def test_evoxbench_is_required_only_for_architecture_problems(self):
        self.assertFalse(project_environment._includes_nas(None))
        self.assertFalse(project_environment._includes_nas("zdt1,bitsp100,regex"))
        self.assertTrue(project_environment._includes_nas("zdt1,C-10/MOP1"))
        self.assertTrue(project_environment._includes_nas(["in1kmop8"]))
        self.assertTrue(project_environment._includes_nas("nb201_test"))

    def test_unified_registry_holds_the_selectable_methods(self):
        self.assertEqual(len(run_all_methods.ALL_METHODS), 31)
        self.assertEqual(len(set(run_all_methods.ALL_METHODS)), 31)
        self.assertEqual(
            {key: len(value) for key, value in run_all_methods.METHOD_GROUPS.items()},
            {"main": 16, "dl_mobo": 13, "generative": 2},
        )
        self.assertTrue(
            set(run_all_methods.ALL_METHODS).isdisjoint(
                run_all_methods.HIDDEN_METHODS
            )
        )

    @patch("experiments.run_all_methods.main", return_value=0)
    def test_ebu_dr_and_bnn_are_selectable_but_not_defaults(self, unified_main):
        run_primary_methods.main(["--dry-run"])
        defaults = run_all_methods.parse_args(unified_main.call_args.args[0])
        self.assertEqual(defaults.methods, list(run_all_methods.PRIMARY_EXPERIMENT_METHODS))
        # EBU-DR and every BNN method are left out of the default run on the
        # user's decision; all of them stay selectable.
        self.assertEqual(
            defaults.methods,
            [
                "GPR-RBF + NSGA-II", "GPR-Matern + NSGA-II", "QR + NSGA-II",
                "GPR-RBF + NSGA-II + DR", "GPR-Matern + NSGA-II + DR", "QR + NSGA-II + DR",
            ],
        )
        optional = set(run_all_methods.OPTIONAL_PRIMARY_METHODS)
        self.assertEqual(len(optional), len(run_all_methods.OPTIONAL_PRIMARY_METHODS))
        self.assertEqual(
            optional,
            {
                *run_all_methods.EBU_DR_METHODS,
                "BNN + NSGA-II", "BNN + NSGA-II + DR",
            },
        )
        for method in run_all_methods.OPTIONAL_PRIMARY_METHODS:
            with self.subTest(method=method):
                run_primary_methods.main(["--methods", method, "--dry-run"])
                args = run_all_methods.parse_args(unified_main.call_args.args[0])
                self.assertEqual(run_all_methods.selected_groups(args.methods), {"main": [method]})
                self.assertTrue(project_environment.METHOD_MODULES[method])

    def test_combined_default_run_is_rejected(self):
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(["--dry-run"])

    def test_two_experiment_groups_partition_the_19_default_methods(self):
        primary = set(run_all_methods.PRIMARY_EXPERIMENT_METHODS)
        baselines = set(run_all_methods.BASELINE_EXPERIMENT_METHODS)
        self.assertEqual(len(primary), 6)
        self.assertEqual(len(baselines), 13)
        self.assertIn("MultiHead-Vallina", baselines)
        # In the default run on the user's decision.
        self.assertIn("MOBO-Vallina", baselines)
        self.assertIn(
            "botorch", project_environment.METHOD_MODULES["MOBO-Vallina"].values()
        )
        # Registered on the user's decision, and selected by name.
        for method in (
            "End2End-GradNorm", "End2End-PcGrad",
            "MultiHead-GradNorm", "MultiHead-PcGrad", "MultipleModels-ICT",
        ):
            self.assertIn(method, run_all_methods.ALL_METHODS)
            self.assertIn(method, run_all_methods.OPTIONAL_BASELINE_METHODS)
            self.assertIn("torch", project_environment.METHOD_MODULES[method].values())
            self.assertEqual(
                result_recording.baseline_result_path("out", method).name,
                f"results_{method.lower().replace('-', '_')}.csv",
            )
        self.assertIn(
            "higher", project_environment.METHOD_MODULES["MultipleModels-ICT"].values()
        )
        self.assertIn("MultipleModels-IOM", baselines)
        self.assertIn("MultipleModels-RoMA", baselines)
        for method in (
            "MultipleModels-IOM", "MultipleModels-RoMA", "MultipleModels-TriMentoring"
        ):
            self.assertIn(method, run_all_methods.ALL_METHODS)
            self.assertIn("torch", project_environment.METHOD_MODULES[method].values())
            self.assertTrue(
                result_recording.baseline_result_path("out", method).name.startswith(
                    "results_multiplemodels_"
                )
            )
        self.assertIn(
            "higher",
            project_environment.METHOD_MODULES["MultipleModels-TriMentoring"].values(),
        )
        # Left out of the default run on the user's decision; still selectable.
        self.assertEqual(
            run_all_methods.OPTIONAL_BASELINE_METHODS,
            (
                "End2End-GradNorm", "End2End-PcGrad",
                "MultiHead-GradNorm", "MultiHead-PcGrad",
                "MultipleModels-ICT", "MultipleModels-TriMentoring",
            ),
        )
        self.assertTrue(baselines.isdisjoint(run_all_methods.OPTIONAL_BASELINE_METHODS))
        self.assertTrue(primary.isdisjoint(baselines))
        self.assertEqual(primary | baselines, set(run_all_methods.DEFAULT_METHODS))
        self.assertEqual(
            set(run_all_methods.MAIN_BASELINE_METHODS),
            {"TGPR-MO", "DDMOEA-GAN", "Prob-RVEA", "Prob-MOEA/D"},
        )

    def test_primary_categories_and_the_removed_ebu_only_methods(self):
        self.assertEqual(
            set(run_all_methods.PRIMARY_METHOD_GROUPS),
            {"normal", "dr", "ebu_dr"},
        )
        # EBU-only and EBU-only-ori-sorting were removed on the user's
        # decision; they are not selectable.
        for removed in ("GPR-RBF + NSGA-II + EBU-only", "GPR-RBF + NSGA-II + EBU-only-ori-sorting"):
            with self.subTest(method=removed):
                self.assertNotIn(removed, run_all_methods.ALL_METHODS)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    run_all_methods.parse_args(["--methods", removed])
        self.assertFalse([method for method in run_all_methods.ALL_METHODS if "EBU-only" in method])
        self.assertTrue(
            all(
                len(methods) == 4
                for methods in run_all_methods.PRIMARY_METHOD_GROUPS.values()
            )
        )

    @patch("experiments.run_all_methods.main")
    def test_fixed_group_entry_injects_its_methods_and_preserves_output_override(self, unified_main):
        unified_main.return_value = 0
        result = run_all_methods.fixed_group_main(
            "primary methods",
            run_all_methods.PRIMARY_EXPERIMENT_METHODS,
            ["--dry-run", "--output-dir", "primary-results"],
        )
        self.assertEqual(result, 0)
        forwarded = unified_main.call_args.args[0]
        self.assertEqual(forwarded[0], "--methods")
        self.assertEqual(
            forwarded[1].split(","),
            list(run_all_methods.PRIMARY_EXPERIMENT_METHODS),
        )
        args = run_all_methods.parse_args(forwarded)
        self.assertEqual(args.output_dir.name, "primary-results")
        default_args = run_all_methods.parse_args(forwarded[:-2])
        self.assertEqual(default_args.output_dir, run_all_methods.REPO_ROOT / "output")

    def test_fixed_group_rejects_methods_from_the_other_group(self):
        with self.assertRaises(SystemExit):
            run_all_methods.fixed_group_main(
                "primary methods",
                run_all_methods.PRIMARY_EXPERIMENT_METHODS,
                ["--methods", "DDMOEA-GAN"],
            )

    def test_hidden_method_is_not_selectable_from_unified_entries(self):
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(
                ["--methods", "XGBoost + NSGA-II", "--dry-run"]
            )

    def test_primary_and_baseline_methods_cannot_be_mixed(self):
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(
                [
                    "--methods",
                    "GPR-RBF + NSGA-II,DDMOEA-GAN",
                    "--dry-run",
                ]
            )

    def test_mixed_selection_routes_to_each_existing_runner(self):
        args = run_all_methods.parse_args(
            [
                "--methods",
                "DDMOEA-GAN,MultipleModels-COM,PCD",
                "--problems",
                "zdt1",
                "--training-sizes",
                "50",
                "--offline-seeds",
                "1",
                "--optimization-seeds",
                "2",
                "--max-workers",
                "7",
                "--dry-run",
            ]
        )
        commands = dict(run_all_methods.build_commands(args))
        self.assertEqual(set(commands), {"main", "dl_mobo", "generative"})
        self.assertIn("DDMOEA-GAN", commands["main"])
        self.assertIn("MultipleModels-COM", commands["dl_mobo"])
        self.assertIn("PCD", commands["generative"])
        self.assertIn("--dry-run", commands["main"])
        self.assertIn("--dry-run", commands["dl_mobo"])
        self.assertIn("--dry-run", commands["generative"])
        for command in commands.values():
            self.assertIn("--max-workers", command)
            self.assertIn("7", command)
            self.assertEqual(
                command[command.index("--output-dir") + 1],
                str(run_all_methods.REPO_ROOT / "output"),
            )

    def test_real_commands_use_only_the_repository_venv(self):
        args = run_all_methods.parse_args(
            ["--methods", "DDMOEA-GAN,MultipleModels-COM,PCD"]
        )
        for _, command in run_all_methods.build_commands(args):
            self.assertEqual(command[0], str(PROJECT_PYTHON))

    def test_d_best_is_a_reference_entry_scored_with_the_baselines(self):
        self.assertEqual(run_all_methods.REFERENCE_ENTRIES, (D_BEST_METHOD,))
        self.assertNotIn(D_BEST_METHOD, run_all_methods.ALL_METHODS)
        args = run_all_methods.parse_args(
            ["--methods", f"{D_BEST_METHOD},PCD", "--problems", "zdt1", "--n-gen", "7", "--dry-run"]
        )
        self.assertEqual(args.output_dir, run_all_methods.REPO_ROOT / "output")
        commands = run_all_methods.build_commands(args)
        # The reference only reads the offline data, so it is scored first.
        self.assertEqual([group for group, _ in commands], ["d_best", "generative"])
        command = commands[0][1]
        self.assertEqual(Path(command[1]).name, "d_best.py")
        self.assertEqual(command[command.index("--problems") + 1], "zdt1")
        self.assertEqual(command[command.index("--n-gen") + 1], "7")
        self.assertIn("--dry-run", command)
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(["--methods", f"{D_BEST_METHOD},GPR-RBF + NSGA-II", "--dry-run"])
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(["--methods", D_BEST_METHOD, "--dataset-source", "lhs"])

    def test_default_run_covers_continuous_and_discrete_problems(self):
        configured = run_all_methods.configured_problem_names(
            run_all_methods.HERE / "config_official_pool.yaml"
        )
        self.assertEqual(len(configured), 29)
        suite = [*configured, *DISCRETE_DEFAULT_PROBLEMS]
        self.assertEqual(len(suite), 56)
        # Left out on the user's decision; both stay selectable by name.
        self.assertFalse({"molecule", "rfp"} & set(suite))

        # Primary methods and baselines write to one folder.
        for methods, entry, groups in (
            (run_all_methods.PRIMARY_EXPERIMENT_METHODS, "primary methods", {"main"}),
            (
                (*run_all_methods.BASELINE_EXPERIMENT_METHODS, *run_all_methods.REFERENCE_ENTRIES),
                "baselines",
                {"d_best", "main", "dl_mobo", "generative"},
            ),
        ):
            with self.subTest(entry=entry):
                args = run_all_methods.parse_args(["--methods", ",".join(methods), "--dry-run"])
                self.assertEqual(args.problems.split(","), suite)
                self.assertEqual(args.output_dir, run_all_methods.REPO_ROOT / "output")
                commands = dict(run_all_methods.build_commands(args))
                self.assertEqual(set(commands), groups)
                for command in commands.values():
                    self.assertEqual(command[command.index("--problems") + 1], args.problems)

        # A selection is forwarded as given.
        chosen = run_all_methods.parse_args(
            ["--methods", "GPR-RBF + NSGA-II", "--problems", "ZDT1,BiTSP20", "--dry-run"]
        )
        self.assertEqual(chosen.problems, "zdt1,bitsp20")
        # The official pool is the only data source: the LHS mode was removed.
        named = run_all_methods.parse_args(
            ["--methods", "GPR-RBF + NSGA-II", "--dataset-source", "official_pool", "--dry-run"]
        )
        self.assertEqual(named.problems.split(","), suite)
        self.assertEqual(named.main_config.name, "config_official_pool.yaml")
        with self.assertRaises(SystemExit):
            run_all_methods.parse_args(
                ["--methods", "GPR-RBF + NSGA-II", "--dataset-source", "lhs", "--dry-run"]
            )

    def test_problem_names_are_read_from_block_and_inline_lists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                "# comment\nn_gen: 100\nproblem_names:\n  - zdt1  # first\n  - 'mo-portfolio'\n"
                "  # molecule is left out\nbnn:\n  - not-a-problem\n",
                encoding="utf-8",
            )
            self.assertEqual(run_all_methods.configured_problem_names(path), ["zdt1", "mo-portfolio"])
            path.write_text("problem_names: [zdt1, \"re21\"]\n", encoding="utf-8")
            self.assertEqual(run_all_methods.configured_problem_names(path), ["zdt1", "re21"])
            path.write_text("n_gen: 100\n", encoding="utf-8")
            self.assertEqual(run_all_methods.configured_problem_names(path), [])
            with self.assertRaises(SystemExit):
                run_all_methods.parse_args(
                    ["--methods", "GPR-RBF + NSGA-II", "--main-config", str(path), "--dry-run"]
                )

    @patch("experiments.run_all_methods.main", return_value=0)
    def test_discrete_baselines_forward_the_default_tasks_to_every_runner(self, unified_main):
        run_baselines.main(["--discrete", "--dry-run"])
        args = run_all_methods.parse_args(unified_main.call_args.args[0])
        self.assertEqual(
            args.methods,
            [*run_all_methods.BASELINE_EXPERIMENT_METHODS, *run_all_methods.REFERENCE_ENTRIES],
        )
        self.assertEqual(args.problems, ",".join(DISCRETE_DEFAULT_PROBLEMS))
        # RFP has no shipped oracle, so only an explicit request selects it.
        self.assertEqual(set(DISCRETE_BENCHMARK_PROBLEMS) - set(DISCRETE_DEFAULT_PROBLEMS), {"rfp"})
        self.assertEqual(len(DISCRETE_DEFAULT_PROBLEMS), 27)
        self.assertEqual(args.output_dir, run_all_methods.REPO_ROOT / "output/discrete_benchmark")
        commands = dict(run_all_methods.build_commands(args))
        self.assertEqual(set(commands), {"d_best", "main", "dl_mobo", "generative"})
        for group, command in commands.items():
            self.assertEqual(command[command.index("--problems") + 1], args.problems)
            size_option = "--train-sizes" if group == "main" else "--training-sizes"
            self.assertNotIn(size_option, command)

    @patch("experiments.run_all_methods.main", return_value=0)
    def test_optional_baselines_are_selectable_but_not_in_the_default_run(self, unified_main):
        run_baselines.main(["--dry-run"])
        default = run_all_methods.parse_args(unified_main.call_args.args[0])
        self.assertIn("MOBO-Vallina", default.methods)
        for method in run_all_methods.OPTIONAL_BASELINE_METHODS:
            self.assertNotIn(method, default.methods)
        dl_command = dict(run_all_methods.build_commands(default))["dl_mobo"]
        self.assertEqual(
            dl_command[dl_command.index("--methods") + 1],
            "End2End-Vallina,MultiHead-Vallina,MultipleModels-Vallina,MultipleModels-COM,"
            "MultipleModels-IOM,MultipleModels-RoMA,MOBO-Vallina",
        )

        for method in run_all_methods.OPTIONAL_BASELINE_METHODS:
            with self.subTest(method=method):
                run_baselines.main(["--methods", method, "--dry-run"])
                chosen = run_all_methods.parse_args(unified_main.call_args.args[0])
                self.assertEqual(chosen.methods, [method])
                commands = dict(run_all_methods.build_commands(chosen))
                self.assertEqual(set(commands), {"dl_mobo"})
                dl_command = commands["dl_mobo"]
                self.assertEqual(dl_command[dl_command.index("--methods") + 1], method)

    @patch("experiments.run_all_methods.main", return_value=0)
    def test_multihead_can_run_alone(self, unified_main):
        from experiments.result_recording import baseline_result_path

        method = "MultiHead-Vallina"
        run_baselines.main(["--methods", method, "--problems", "zdt1,regex"])
        args = run_all_methods.parse_args(unified_main.call_args.args[0])
        commands = dict(run_all_methods.build_commands(args))
        self.assertEqual(set(commands), {"dl_mobo"})
        command = commands["dl_mobo"]
        self.assertEqual(command[command.index("--methods") + 1], method)
        self.assertEqual(command[command.index("--problems") + 1], "zdt1,regex")
        self.assertIn("torch", project_environment.METHOD_MODULES[method].values())
        self.assertEqual(baseline_result_path(args.output_dir, method),
                         args.output_dir / "results" / "results_multihead_vallina.csv")

    def test_discrete_dl_and_generative_resume_checks_candidate_archive(self):
        from experiments.DL_MOBO_baseline import core as dl
        from experiments.generative_baseline import common as generative
        from experiments.result_recording import baseline_result_path

        nadir = get_nadir_point("bitsp20")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for runner, method, settings in (
                (dl, "MOBO-Vallina", {"configured_n_gen": 100, "configured_pop_size": 100}),
                (generative, "PCD", {"configured_output_size": 100}),
            ):
                with self.subTest(method=method):
                    # Candidate files are named from the run folder, which is
                    # the folder above results/.
                    csv_path = baseline_result_path(root, method)
                    self.assertEqual(csv_path.parent, root / "results")
                    archive = root / f"{method}.npz"
                    row = {
                        **settings,
                        "problem": "bitsp20",
                        "method": method,
                        "protocol_version": "test",
                        "configuration_hash": "test",
                        "training_size": 100,
                        "offline_seed": 1,
                        "opt_seed": 1,
                        # Bounds that put the nadir point at one.
                        "objective_min": json.dumps((nadir - 1.0).tolist()),
                        "objective_max": json.dumps(nadir.tolist()),
                        "hv_reference_point_normalized": "[2.2, 2.2]",
                        "candidate_file": archive.name,
                        "status": "success",
                    }
                    runner.append_row(csv_path, row)
                    self.assertEqual(runner.read_success_keys(csv_path), set())
                    archive.touch()
                    self.assertEqual(runner.read_success_keys(csv_path), {runner.result_key(row)})

    @patch("experiments.run_all_methods.subprocess.run")
    def test_dispatch_continues_and_reports_child_failure(self, run):
        run.side_effect = [
            type("Result", (), {"returncode": 0})(),
            type("Result", (), {"returncode": 3})(),
        ]
        exit_code = run_all_methods.main(
            ["--methods", "DDMOEA-GAN,PCD", "--dry-run"]
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
