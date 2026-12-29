"""Per-seed persistence checks without running expensive baseline algorithms."""

from __future__ import annotations

import csv
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.DL_MOBO_baseline import core
from experiments.DL_MOBO_baseline import run as runner
from experiments.DL_MOBO_baseline.run import _publish_result, _run_stage
from src.problem_specs import get_nadir_point


# Bounds that put the RE34 nadir point at one; its HV reference is 2.2 times that.
RE34_MAX = get_nadir_point("re34")
RE34_MIN = RE34_MAX - 1.0


def _row(offline_seed, opt_seed, status="success"):
    return {
        "protocol_version": core.current_protocol_version("MOBO-Vallina", "re34"),
        "configuration_hash": "unchanged-algorithm",
        "problem": "re34",
        "method": "MOBO-Vallina",
        "training_size": 50,
        "offline_seed": offline_seed,
        "opt_seed": opt_seed,
        "configured_n_gen": 100,
        "configured_pop_size": 100,
        "objective_min": json.dumps(RE34_MIN.tolist()),
        "objective_max": json.dumps(RE34_MAX.tolist()),
        "hv_reference_point_normalized": "[2.2, 2.2, 2.2]",
        "status": status,
    }


def _fake_worker(payload, job_id, result_queue, saved_event, stopping_event):
    """Spawn-safe stand-in exercising the real parent/worker handshake."""

    rows = []
    for seed in payload["opt_seeds"]:
        row = _row(payload["offline_seed"], seed, payload.get("status", "success"))
        if "configuration_hash" in payload:
            row["configuration_hash"] = payload["configuration_hash"]
        _publish_result(row, job_id, result_queue, saved_event, stopping_event)
        # Acknowledgement must mean the CSV already exists, not just that the
        # result was queued. Also verify the resume reader can use it now.
        if row["status"] == "success":
            assert core.result_key(row) in core.read_success_keys(payload["csv_path"])
        rows.append(row)
        if payload.get("hard_exit"):
            os._exit(17)
        if seed == payload.get("crash_after"):
            raise RuntimeError("simulated interruption after a saved seed")
    return rows


class ParentWriterTests(unittest.TestCase):
    def _run(self, directory, workers, *, crash_after=None, status="success"):
        path = Path(directory) / "dl_baselines.csv"
        stage = [
            (("MOBO-Vallina", "re34", 50, offline_seed), (1, 2))
            for offline_seed in (1, 2)
        ]
        failures = []
        progress = []

        def payload_for(task, seeds):
            return {
                "offline_seed": task[3], "opt_seeds": seeds,
                "csv_path": path, "crash_after": crash_after, "status": status,
            }

        def record_group(task, seeds, rows=None, error=None):
            if error is not None:
                failures.append((task, seeds, str(error)))
            else:
                for row in rows:
                    core.append_row(path, row)
                    progress.append((task, seeds, row["status"]))

        _run_stage(stage, workers, payload_for, record_group, worker=_fake_worker)
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        return path, rows, failures, progress

    def test_single_and_parallel_workers_save_once_per_seed(self):
        for workers in (1, 2):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as directory:
                path, rows, failures, progress = self._run(directory, workers)
                self.assertEqual(len(rows), 4)  # No duplicates from future.result().
                self.assertEqual(len(core.read_success_keys(path)), 4)
                self.assertEqual(len(progress), 4)
                self.assertTrue(all(len(seeds) == 1 for _, seeds, _ in progress))
                self.assertEqual(failures, [])

    def test_group_failure_keeps_saved_rows_and_counts_only_remaining_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            path, rows, failures, progress = self._run(directory, 2, crash_after=1)
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(core.read_success_keys(path)), 2)
            self.assertEqual(len(progress), 2)
            self.assertEqual(len(failures), 2)
            self.assertTrue(all(seeds == (2,) for _, seeds, _ in failures))

    def test_failed_rows_are_saved_but_not_resumed_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path, rows, failures, progress = self._run(directory, 2, status="failed")
            self.assertEqual(len(rows), 4)
            self.assertEqual(core.read_success_keys(path), set())
            self.assertEqual(len(progress), 4)
            self.assertEqual(failures, [])

    def test_broken_pool_preserves_row_and_reports_unstarted_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dl_baselines.csv"
            stage = [
                (("MOBO-Vallina", "re34", 50, offline), (1, 2))
                for offline in (1, 2, 3)
            ]
            failures = []

            def payload_for(task, seeds):
                return {
                    "offline_seed": task[3], "opt_seeds": seeds,
                    "csv_path": path, "hard_exit": True,
                }

            def record_group(task, seeds, rows=None, error=None):
                if error is not None:
                    failures.append((task, seeds))
                else:
                    for row in rows:
                        core.append_row(path, row)

            _run_stage(stage, 1, payload_for, record_group, worker=_fake_worker)
            self.assertEqual(core.read_success_keys(path), {core.result_key(_row(1, 1))})
            self.assertEqual(
                sorted((task[3], seeds) for task, seeds in failures),
                [(1, (2,)), (2, (1, 2)), (3, (1, 2))],
            )

    def test_cli_resume_skips_saved_seeds_after_partial_group_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "results" / "results_mobo_vallina.csv"
            crash_after = 1

            def stage_runner(stage, workers, payload_for, record_group):
                def fake_payload(task, seeds):
                    payload = payload_for(task, seeds)
                    return {
                        "offline_seed": task[3], "opt_seeds": seeds,
                        "csv_path": path, "crash_after": crash_after,
                        "configuration_hash": core.method_configuration_hash(
                            task[0], payload["neural_config"],
                            payload["trainer_configs"], payload["mobo_config"],
                        ),
                    }

                _run_stage(stage, workers, fake_payload, record_group, worker=_fake_worker)

            argv = [
                "--methods", "MOBO-Vallina", "--problems", "re34",
                "--training-sizes", "50", "--offline-seeds", "1,2",
                "--optimization-seeds", "1,2", "--max-workers", "2",
                "--output-dir", str(root), "--resume",
            ]
            output = io.StringIO()
            with patch.object(runner, "_run_stage", side_effect=stage_runner):
                with contextlib.redirect_stdout(output):
                    self.assertEqual(runner.main(argv), 1)
                    self.assertEqual(len(core.read_success_keys(path)), 2)
                    crash_after = None
                    self.assertEqual(runner.main(argv), 0)
                    self.assertEqual(len(core.read_success_keys(path)), 4)
                    self.assertEqual(runner.main(argv), 0)
            with path.open(newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            self.assertIn("skipped=2", output.getvalue())
            self.assertIn("skipped=4", output.getvalue())


class GroupEmissionTests(unittest.TestCase):
    def test_interrupted_group_resumes_only_missing_seeds_and_reuses_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dl_baselines.csv"
            x = np.array([[0.2, 0.8], [0.8, 0.2]])
            data = {
                "X_train": x, "y_train": x, "X_test": x, "y_test": x,
                "offline_indices": np.arange(2),
            }
            task = SimpleNamespace(
                problem=SimpleNamespace(xl=np.zeros(2), xu=np.ones(2)),
                nadir_point=np.ones(2),
            )
            predictor = SimpleNamespace(baseline_x=x)
            evaluation = {
                "candidates": x, "surrogate_y": x, "real_y": x,
                "MSEsur_real": 0.0, "HVreal": 1.0, "HVreal_75th": 0.8, "HVreal_50th": 0.6,
                "objective_min": RE34_MIN, "objective_max": RE34_MAX,
                "normalized_ref": np.full(3, 2.2),
            }
            kwargs = {
                "method": "MOBO-Vallina", "problem": "re34", "training_size": 50,
                "offline_seed": 1, "opt_seeds": (1, 2, 3),
                "all_training_sizes": (50,), "subset_cache_dir": root / "cache",
                "output_dir": root, "n_gen": 100, "pop_size": 100,
                "neural_config": {}, "trainer_configs": {}, "mobo_config": {},
                "device_name": "cpu", "completed": set(),
                "on_result": lambda row: core.append_row(path, row),
            }
            visited = []

            def optimize(fitted, task, seed, **settings):
                self.assertIs(fitted, predictor)
                visited.append(seed)
                if seed == 2 and visited == [1, 2]:
                    self.assertEqual(len(core.read_success_keys(path)), 1)
                    raise KeyboardInterrupt("simulated allocation end")
                return x, float("nan")

            with (
                patch.object(core, "ensure_import_paths"),
                patch.object(core, "load_data", return_value=(task, data)),
                patch.object(core, "resolve_device", return_value="cpu"),
                patch.object(core, "fit_mobo_predictor", return_value=predictor) as fit,
                patch.object(core, "test_mse", return_value=0.0),
                patch.object(core, "optimize_mobo", side_effect=optimize),
                patch.object(core, "evaluate_candidates", return_value=evaluation),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    core.run_group(**kwargs)
                kwargs["completed"] = core.read_success_keys(path)
                rows = core.run_group(**kwargs)
                self.assertEqual([row["opt_seed"] for row in rows], [2, 3])
                self.assertEqual(fit.call_count, 2)  # Once per invocation, not per seed.
            self.assertEqual(visited, [1, 2, 2, 3])
            self.assertEqual(len(core.read_success_keys(path)), 3)

    def test_fit_failure_emits_every_failed_seed(self):
        x = np.ones((2, 2))
        data = {"X_train": x, "X_test": x, "offline_indices": np.arange(2)}
        task = SimpleNamespace(problem=SimpleNamespace(xl=np.zeros(2), xu=np.ones(2)))
        emitted = []
        with (
            patch.object(core, "ensure_import_paths"),
            patch.object(core, "load_data", return_value=(task, data)),
            patch.object(core, "resolve_device", return_value="cpu"),
            patch.object(core, "fit_mobo_predictor", side_effect=ValueError("fit failed")),
        ):
            rows = core.run_group(
                method="MOBO-Vallina", problem="re34", training_size=50,
                offline_seed=1, opt_seeds=(1, 2), all_training_sizes=(50,),
                subset_cache_dir=Path("unused"), output_dir=Path("unused"),
                n_gen=100, pop_size=100, neural_config={}, trainer_configs={},
                mobo_config={}, device_name="cpu", completed=set(),
                on_result=emitted.append,
            )
        self.assertEqual(emitted, rows)
        self.assertEqual([row["opt_seed"] for row in emitted], [1, 2])
        self.assertTrue(all(row["status"] == "failed" for row in emitted))


if __name__ == "__main__":
    unittest.main()
