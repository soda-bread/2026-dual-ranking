"""The settings of the experiment are written in one file and read by every runner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from experiments import run_all_methods
from experiments.shared_settings import (
    FAMILY_SHARED_KEYS,
    SHARED_CONFIG_PATH,
    apply_shared_settings,
    load_shared_settings,
)

HERE = Path(__file__).resolve().parent
DL_CONFIG = HERE / "DL_MOBO_baseline" / "config.yaml"
GENERATIVE_CONFIG = HERE / "generative_baseline" / "config.yaml"
EXPERIMENT_KEYS = (
    "problems", "dataset_source", "training_sizes", "offline_seeds", "optimization_seeds",
)


def _shared_file(directory, **changes):
    """A copy of the main configuration with other settings of the experiment."""

    config = yaml.safe_load(SHARED_CONFIG_PATH.read_text(encoding="utf-8"))
    names = changes.pop("problem_names", ["zdt1", "re21"])
    del config["problem_names"]
    config["sample_size_ablation"].update(changes)
    path = Path(directory).resolve() / "main.yaml"
    # The unified entry reads this list without PyYAML, in one of two layouts.
    path.write_text(
        f"problem_names: [{', '.join(names)}]\n" + yaml.safe_dump(config),
        encoding="utf-8",
    )
    return path


def _option(command, name):
    return command[command.index(name) + 1]


class SharedSettingsTests(unittest.TestCase):
    def test_the_main_file_writes_each_setting_once(self):
        config = yaml.safe_load(SHARED_CONFIG_PATH.read_text(encoding="utf-8"))
        block = config["sample_size_ablation"]
        # The budget is written in the block that every runner reads first.
        self.assertNotIn("n_gen", config)
        self.assertNotIn("pop_size", config)
        shared = load_shared_settings()
        self.assertEqual(shared["problems"], config["problem_names"])
        self.assertEqual(shared["dataset_source"], "official_pool")
        self.assertEqual(shared["training_sizes"], block["offline_sample_sizes"])
        self.assertEqual(shared["offline_seeds"], block["offline_seeds"])
        self.assertEqual(shared["optimization_seeds"], block["optimization_seeds"])
        self.assertEqual((shared["n_gen"], shared["pop_size"]), (block["n_gen"], block["pop_size"]))
        self.assertEqual(shared["output_dir"], HERE.parent / "output")
        self.assertEqual(shared["subset_cache_dir"], HERE / "data_subsets")

    def test_family_files_hold_no_setting_of_the_experiment(self):
        for path in (DL_CONFIG, GENERATIVE_CONFIG):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(set(config) & set(FAMILY_SHARED_KEYS), set(), path)

    def test_both_families_receive_the_settings_of_the_main_file(self):
        from experiments.DL_MOBO_baseline.core import load_config as load_dl
        from experiments.generative_baseline.common import load_config as load_generative

        shared = load_shared_settings()
        for load, path in ((load_dl, DL_CONFIG), (load_generative, GENERATIVE_CONFIG)):
            config = load(path)
            for key in EXPERIMENT_KEYS:
                self.assertEqual(config[key], shared[key], (path, key))
            self.assertEqual(
                config["optimizer"],
                {"n_gen": shared["n_gen"], "pop_size": shared["pop_size"]},
            )
            # A run submits as many designs as the population of the search.
            self.assertEqual(config["output_size"], shared["pop_size"])
            self.assertEqual(Path(config["output_dir"]), shared["output_dir"])
            self.assertEqual(Path(config["subset_cache_dir"]), shared["subset_cache_dir"])

    def test_a_family_file_that_repeats_a_shared_setting_is_refused(self):
        for key, value in (
            ("problems", ["zdt1"]),
            ("training_sizes", [50]),
            ("offline_seeds", [1]),
            ("optimizer", {"n_gen": 5, "pop_size": 10}),
            ("output_size", 10),
            ("output_dir", "elsewhere"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "written only in"):
                    apply_shared_settings({"methods": ["PCD"], key: value}, Path("family.yaml"))

    def test_a_main_file_without_a_shared_setting_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(directory)
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            del config["sample_size_ablation"]["offline_seeds"]
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "offline_seeds"):
                load_shared_settings(path)

    def test_another_main_file_changes_every_runner_alike(self):
        from experiments import d_best
        from experiments.DL_MOBO_baseline import run as dl_run
        from experiments.generative_baseline import run as generative_run

        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(
                directory,
                offline_sample_sizes=[60, 120],
                offline_seeds=[3],
                optimization_seeds=[4, 5],
                n_gen=7,
                pop_size=12,
            )
            dl, _ = dl_run.parse_args(["--shared-config", str(path), "--dry-run"])
            generative, _ = generative_run.parse_args(
                ["--shared-config", str(path), "--dry-run"]
            )
            reference = d_best.parse_args(["--config", str(path), "--dry-run"])
        for args in (dl, generative, reference):
            self.assertEqual(args.problems, ["zdt1", "re21"])
            self.assertEqual(args.training_sizes, [60, 120])
            self.assertEqual(args.offline_seeds, [3])
            self.assertEqual(args.optimization_seeds, [4, 5])
        self.assertEqual((dl.n_gen, dl.pop_size), (7, 12))
        self.assertEqual((reference.n_gen, reference.pop_size, reference.output_size), (7, 12, 12))
        self.assertEqual(generative.output_size, 12)
        self.assertEqual(dl.output_dir, generative.output_dir)
        self.assertEqual(dl.subset_cache_dir, generative.subset_cache_dir)
        self.assertEqual(dl.subset_cache_dir, reference.subset_cache_dir)

    def test_command_line_values_still_take_precedence(self):
        from experiments.DL_MOBO_baseline import run as dl_run
        from experiments.generative_baseline import run as generative_run

        dl, _ = dl_run.parse_args(
            ["--training-sizes", "70", "--n-gen", "3", "--pop-size", "8", "--dry-run"]
        )
        generative, _ = generative_run.parse_args(
            ["--training-sizes", "70", "--output-size", "8", "--dry-run"]
        )
        self.assertEqual((dl.training_sizes, dl.n_gen, dl.pop_size), ([70], 3, 8))
        self.assertEqual((generative.training_sizes, generative.output_size), ([70], 8))


class UnifiedEntryTests(unittest.TestCase):
    METHODS = f"{run_all_methods.D_BEST_METHOD},TGPR-MO,MOBO-Vallina,PCD"

    def _commands(self, path, *options):
        args = run_all_methods.parse_args(
            ["--methods", self.METHODS, "--main-config", str(path), "--dry-run", *options]
        )
        return dict(run_all_methods.build_commands(args))

    def test_every_family_is_given_the_main_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(directory)
            commands = self._commands(path)
        self.assertEqual(set(commands), {"d_best", "main", "dl_mobo", "generative"})
        for group in ("d_best", "main"):
            self.assertEqual(_option(commands[group], "--config"), str(path))
        for group in ("dl_mobo", "generative"):
            self.assertEqual(_option(commands[group], "--shared-config"), str(path))
        # Without an option, every family reads the budget from the main file.
        for command in commands.values():
            self.assertNotIn("--pop-size", command)
            self.assertNotIn("--output-size", command)

    def test_a_population_size_is_the_output_size_of_the_generative_family(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(directory)
            commands = self._commands(path, "--pop-size", "40")
            chosen = self._commands(path, "--pop-size", "40", "--output-size", "30")
        for group in ("d_best", "main", "dl_mobo"):
            self.assertEqual(_option(commands[group], "--pop-size"), "40")
        self.assertEqual(_option(commands["generative"], "--output-size"), "40")
        self.assertEqual(_option(chosen["generative"], "--output-size"), "30")


class GenerativeComparisonGroupTests(unittest.TestCase):
    """A generative run has no generations; its rows carry those of the experiment."""

    @staticmethod
    def _row(n_gen):
        import numpy as np

        from experiments.generative_baseline.common import base_row

        data = {
            "X_train": np.zeros((45, 3)),
            "X_test": np.zeros((7, 3)),
            "offline_indices": np.arange(50),
        }
        return base_row("zdt1", "PCD", 50, 1, 2, data, 100, "hash", n_gen)

    def test_rows_record_the_generations_of_the_experiment(self):
        from experiments.generative_baseline.common import RESULT_FIELDS, result_key

        row, other = self._row(60), self._row(100)
        self.assertIn("configured_n_gen", RESULT_FIELDS)
        self.assertEqual((row["configured_n_gen"], row["configured_output_size"]), (60, 100))
        # Another budget is another run, as for the methods that search in generations.
        self.assertNotEqual(result_key(row), result_key(other))

    def test_rows_saved_without_the_column_belong_to_the_default_budget(self):
        import csv
        from unittest.mock import patch

        from experiments.generative_baseline.common import (
            RESULT_FIELDS, read_success_keys, result_key,
        )

        row = {**self._row(100), "status": "success"}
        old_fields = [name for name in RESULT_FIELDS if name != "configured_n_gen"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results_pcd.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, old_fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerow(row)
            with patch("src.metrics.evaluation_references_are_current", return_value=True):
                keys = read_success_keys(path)
        self.assertEqual(keys, {result_key(row)})
        self.assertNotIn(result_key(self._row(60)), keys)

    def test_the_runner_takes_the_generations_from_the_main_file(self):
        from experiments.generative_baseline import run as generative_run

        default, _ = generative_run.parse_args(["--dry-run"])
        self.assertEqual(default.n_gen, load_shared_settings()["n_gen"])
        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(directory, n_gen=60)
            shared, _ = generative_run.parse_args(["--shared-config", str(path), "--dry-run"])
        chosen, _ = generative_run.parse_args(["--n-gen", "40", "--dry-run"])
        self.assertEqual((shared.n_gen, chosen.n_gen), (60, 40))

    def test_the_unified_entry_forwards_the_generations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _shared_file(directory)
            options = ["--methods", "MOBO-Vallina,PCD", "--main-config", str(path), "--dry-run"]
            plain = dict(run_all_methods.build_commands(run_all_methods.parse_args(options)))
            chosen = dict(run_all_methods.build_commands(
                run_all_methods.parse_args([*options, "--n-gen", "60"])
            ))
        self.assertNotIn("--n-gen", plain["generative"])
        for group in ("dl_mobo", "generative"):
            self.assertEqual(_option(chosen[group], "--n-gen"), "60")


if __name__ == "__main__":
    unittest.main()
