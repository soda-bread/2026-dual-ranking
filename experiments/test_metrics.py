"""The evaluation follows Off-MOO-Bench: reference point, percentiles, D(best)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import d_best
from experiments.method_registry import D_BEST_METHOD
from src.metrics import (
    HV_COLUMNS,
    best_solution_indices,
    candidate_metric_context,
    hv_reference_is_current,
    hv_reference_point,
    percentile_solutions,
    score_objectives,
    score_percentiles,
)
from src.problem_specs import get_nadir_point


# Two fronts of a two-objective minimization problem.  Rows 0-2 are mutually
# non-dominated and dominate rows 3-6, which are mutually non-dominated too.
FRONTS = np.array([
    [0.0, 4.0], [1.0, 2.0], [4.0, 0.0],
    [1.0, 5.0], [2.0, 3.0], [3.0, 2.5], [5.0, 1.0],
])


def _upstream_hv():
    """The hypervolume function of the vendored Off-MOO-Bench code."""
    from src.offline_moo_adapter import ensure_offline_moo_on_path

    ensure_offline_moo_on_path()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from off_moo_bench.evaluation.metrics import hv
    return hv


class ReferencePointTests(unittest.TestCase):
    def test_reference_is_the_normalized_nadir_point_times_2_2(self):
        # The VLMOP1 nadir point is (4, 4).
        np.testing.assert_allclose(
            hv_reference_point("vlmop1", [0.0, 0.0], [16.0, 8.0]), [0.55, 1.1],
        )
        hv, lower, upper = candidate_metric_context(
            "vlmop1", None, np.array([[0.0, 0.0], [16.0, 8.0]]),
        )
        np.testing.assert_allclose(hv.ref_point, [0.55, 1.1])
        np.testing.assert_array_equal((lower, upper), ([0.0, 0.0], [16.0, 8.0]))

    def test_hypervolume_equals_the_upstream_function(self):
        try:
            upstream_hv = _upstream_hv()
        except ImportError as error:
            self.skipTest(f"Off-MOO-Bench is not importable: {error}")
        rng = np.random.default_rng(0)
        for problem, task_name in (("zdt1", "ZDT1-Exact-v0"), ("vlmop3", "VLMOP3-Exact-v0")):
            with self.subTest(problem=problem):
                nadir = get_nadir_point(problem)
                lower = nadir - rng.uniform(1.0, 3.0, len(nadir))
                upper = nadir + rng.uniform(-0.5, 2.0, len(nadir))
                values = rng.uniform(lower, upper, (40, len(nadir)))
                hv, obj_min, obj_max = candidate_metric_context(
                    problem, None, np.vstack((lower, upper)),
                )
                normalized = (values - obj_min) / (obj_max - obj_min)
                normalized_nadir = (nadir - obj_min) / (obj_max - obj_min)
                self.assertAlmostEqual(
                    score_objectives(values, hv, obj_min, obj_max),
                    upstream_hv(normalized_nadir, normalized, task_name),
                    places=12,
                )

        # Upstream drops Molecule rows whose normalized objectives are all one.
        values = np.array([[1.0, 1.0], [0.5, 1.5]])
        hv, obj_min, obj_max = candidate_metric_context(
            "molecule", None, np.array([[0.0, 0.0], [1.0, 1.0]]), nadir_point=[1.0, 1.0],
        )
        ours = score_objectives(values, hv, obj_min, obj_max)
        self.assertAlmostEqual(ours, upstream_hv(np.ones(2), values, "Molecule-Exact-v0"))
        self.assertAlmostEqual(ours, 1.7 * 0.7)

    def test_a_saved_reference_is_checked_against_its_own_bounds(self):
        lower, upper = "[0.0, 0.0]", "[16.0, 8.0]"
        self.assertTrue(hv_reference_is_current("vlmop1", "[0.55, 1.1]", lower, upper))
        self.assertTrue(hv_reference_is_current("VLMOP1", "[0.55, 1.1]", lower, upper))
        for reference, low, high in (
            ("[1.1, 1.1]", lower, upper),          # the fixed point used before
            ("[0.55, 1.1]", lower, "[8.0, 8.0]"),  # other bounds, other reference
            ("[0.55]", lower, upper),
            ("[0.55, 1.1]", lower, lower),         # no objective range
            ("not json", lower, upper),
            (None, lower, upper),
            ("[0.55, 1.1]", None, upper),
        ):
            with self.subTest(reference=reference, low=low, high=high):
                self.assertFalse(hv_reference_is_current("vlmop1", reference, low, high))
        self.assertFalse(hv_reference_is_current("no-such-problem", "[0.55, 1.1]", lower, upper))


class SelectionTests(unittest.TestCase):
    def test_best_solutions_follow_the_nsga2_selection(self):
        # Whole fronts first, then the least crowded rows of the last front.
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 2), [0, 2])
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 3), [0, 1, 2])
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 5), [0, 1, 2, 3, 6])
        # Row 5 has the larger crowding distance of the two inner rows (1.25 against 1.125).
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 6), [0, 1, 2, 3, 5, 6])
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 7), np.arange(7))
        np.testing.assert_array_equal(best_solution_indices(FRONTS, 50), np.arange(7))
        # The selection does not depend on the scale of an objective.
        np.testing.assert_array_equal(
            best_solution_indices(FRONTS * [1000.0, 0.001] + [5.0, -3.0], 6), [0, 1, 2, 3, 5, 6],
        )

    def test_repeated_objective_vectors_count_as_fully_crowded(self):
        values = np.vstack((FRONTS, FRONTS[[4]]))
        # The copy of row 4 is passed over although both inner rows are kept.
        np.testing.assert_array_equal(best_solution_indices(values, 7), [0, 1, 2, 3, 4, 5, 6])

    def test_invalid_input_is_rejected(self):
        for values, count in ((FRONTS, 0), (FRONTS[:0], 1), (FRONTS[0], 1)):
            with self.subTest(count=count), self.assertRaises(ValueError):
                best_solution_indices(values, count)
        with self.assertRaises(ValueError):
            best_solution_indices(np.array([[0.0, np.nan], [1.0, 1.0]]), 1)

    def test_percentiles_remove_the_best_quarter_and_half(self):
        values = np.vstack((FRONTS, [[6.0, 6.0]]))  # eight rows; the last is dominated by all
        np.testing.assert_array_equal(
            percentile_solutions(values, 0.75), values[[1, 3, 4, 5, 6, 7]],
        )
        # Half: the first front and the first extreme row of the second one.
        np.testing.assert_array_equal(
            percentile_solutions(values, 0.50), values[[4, 5, 6, 7]],
        )
        # As upstream, the number of removed rows is rounded down.
        np.testing.assert_array_equal(percentile_solutions(values[:3], 0.75), values[:3])
        np.testing.assert_array_equal(percentile_solutions(values[:3], 0.50), values[[1, 2]])
        self.assertEqual(len(percentile_solutions(values[:0], 0.5)), 0)
        with self.assertRaises(ValueError):
            percentile_solutions(values, 1.0)

    def test_percentile_hypervolume_scores_what_is_left(self):
        values = np.vstack((FRONTS, [[6.0, 6.0]]))
        hv, lower, upper = candidate_metric_context(
            "zdt1", None, np.array([[0.0, 0.0], [10.0, 10.0]]), nadir_point=[10.0, 10.0],
        )
        scores = score_percentiles(values, hv, lower, upper)
        self.assertEqual(set(scores), set(HV_COLUMNS) - {"HVreal"})
        full = score_objectives(values, hv, lower, upper)
        self.assertGreater(full, scores["HVreal_75th"])
        self.assertGreater(scores["HVreal_75th"], scores["HVreal_50th"])
        self.assertAlmostEqual(
            scores["HVreal_50th"], score_objectives(values[[4, 5, 6, 7]], hv, lower, upper),
        )
        # Rows (2, 3), (3, 2.5) and (5, 1) against the reference point (22, 22).
        self.assertAlmostEqual(
            scores["HVreal_50th"],
            (20 * 19 + (22 - 3) * (3 - 2.5) + (22 - 5) * (2.5 - 1)) / 100,
        )


class DBestTests(unittest.TestCase):
    @staticmethod
    def _data():
        return {
            "y_offline": np.vstack((FRONTS, [[np.nan, 1.0]])),
            # Bounds of the official training and test objectives.
            "metric_reference_values": np.array([[0.0, 0.0], [1.0, 7.8250663], [0.5, 0.5]]),
            "offline_indices": np.arange(8),
        }

    def test_d_best_scores_the_best_stored_offline_objectives(self):
        scored = d_best.score_subset("zdt1", self._data(), 5)
        hv, lower, upper = candidate_metric_context(
            "zdt1", None, self._data()["metric_reference_values"],
        )
        np.testing.assert_allclose(scored["normalized_ref"], [2.2, 2.2])
        self.assertEqual(scored["selected_count"], 5)
        best = FRONTS[[0, 1, 2, 3, 6]]
        self.assertEqual(scored["HVreal"], score_objectives(best, hv, lower, upper))
        self.assertEqual(
            {name: scored[name] for name in ("HVreal_75th", "HVreal_50th")},
            score_percentiles(best, hv, lower, upper),
        )
        # With fewer offline rows than requested, every finite row is kept.
        self.assertEqual(d_best.score_subset("zdt1", self._data(), 100)["selected_count"], 7)

    def test_rows_are_written_once_per_optimization_seed_and_resumed(self):
        args = SimpleNamespace(n_gen=100, pop_size=100, output_size=5)
        rows = d_best.build_rows("zdt1", 8, 3, [1, 2], self._data(), args)
        self.assertEqual([row["opt_seed"] for row in rows], [1, 2])
        self.assertEqual({row["method"] for row in rows}, {D_BEST_METHOD})
        self.assertEqual({row["status"] for row in rows}, {"success"})
        self.assertEqual(len({row["HVreal"] for row in rows}), 1)
        self.assertEqual(json.loads(rows[0]["hv_reference_point_normalized"]), [2.2, 2.2])
        self.assertEqual((rows[0]["lhs_seed"], rows[0]["training_size"]), (3, 8))

        from experiments.result_recording import append_csv_rows

        with tempfile.TemporaryDirectory() as directory:
            path = d_best.result_path(directory)
            self.assertEqual(path, Path(directory) / "results_d_best.csv")
            self.assertEqual(d_best.read_success_keys(path), set())
            failed = dict(rows[1], opt_seed=3, status="failed", HVreal="")
            stale = dict(rows[1], opt_seed=4, hv_reference_point_normalized="[1.1, 1.1]")
            append_csv_rows(path, d_best.RESULT_FIELDS, [*rows, failed, stale])
            keys = d_best.read_success_keys(path)
            self.assertEqual(
                keys,
                {(d_best.PROTOCOL_VERSION, "zdt1", 100, 100, 8, 3, seed, 5) for seed in (1, 2)},
            )

    def test_a_subset_without_finite_objectives_is_recorded_as_failed(self):
        data = dict(self._data(), y_offline=np.full((3, 2), np.nan))
        args = SimpleNamespace(n_gen=100, pop_size=100, output_size=5)
        rows = d_best.build_rows("zdt1", 3, 1, [1], data, args)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertIn("ValueError", rows[0]["error_message"])


if __name__ == "__main__":
    unittest.main()
