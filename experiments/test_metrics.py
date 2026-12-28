"""The evaluation follows Off-MOO-Bench: reference point, percentiles, D(best)."""

from __future__ import annotations

import ast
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
    HV_PERCENTILES,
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


# Upstream commit 03c0867 as text edits of ``utils.py``, for a submodule that
# is pinned before it.
UPSTREAM_FIX_03C0867 = (
    (
        "def get_N_nondominated_index(Y_all, num_ret, is_all_data=False) -> List[int]:\n"
        "    if is_all_data:",
        "def get_N_nondominated_index(Y_all, num_ret, is_all_data=False) -> List[int]:\n"
        "    assert num_ret >= 0\n"
        "    if num_ret == 0:\n"
        "        return []\n"
        "    if is_all_data:",
    ),
    ("indices_select += [int(i) for i in I]", "indices_select += [int(front[i]) for i in I]"),
)
# The same commit in ``off_moo_bench/utils.py``.
UPSTREAM_FIX_03C0867_BENCH = (
    (
        "fronts = NonDominatedSorting().do(Y, return_rank=True, n_stop_if_ranked=num_ret)",
        "fronts = NonDominatedSorting().do(Y, return_rank=True, n_stop_if_ranked=num_ret)[0]",
    ),
    ("indices_select += [int(i) for i in I]", "indices_select += [int(front[i]) for i in I]"),
)


def _function_definitions(source):
    return {
        node.name: ast.dump(node)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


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


class UpstreamCopyTests(unittest.TestCase):
    def test_selection_functions_are_the_upstream_ones(self):
        from src import off_moo_selection
        from src.offline_moo_adapter import offline_moo_root

        try:
            upstream = (offline_moo_root() / "utils.py").read_text(encoding="utf-8")
        except (OSError, RuntimeError) as error:
            self.skipTest(f"Off-MOO-Bench is not available: {error}")
        if "int(front[i])" not in upstream:
            for before, after in UPSTREAM_FIX_03C0867:
                self.assertEqual(upstream.count(before), 1)
                upstream = upstream.replace(before, after)
        ours = _function_definitions(Path(off_moo_selection.__file__).read_text(encoding="utf-8"))
        theirs = _function_definitions(upstream)
        bench_only = "get_N_nondominated_indices"
        self.assertEqual(
            set(ours),
            {
                "calc_crowding_distance", "_get_fronts", "get_N_nondominated_index",
                "get_quantile_solutions", bench_only,
            },
        )
        for name, definition in ours.items():
            if name == bench_only:
                continue
            with self.subTest(function=name):
                self.assertEqual(definition, theirs[name])

        # ``off_moo_bench/utils.py``: the function of the ParetoFlow selection.
        bench = (offline_moo_root() / "off_moo_bench" / "utils.py").read_text(encoding="utf-8")
        if "int(front[i])" not in bench:
            for before, after in UPSTREAM_FIX_03C0867_BENCH:
                self.assertEqual(bench.count(before), 1)
                bench = bench.replace(before, after)
        theirs = _function_definitions(bench)
        for name in (bench_only, "calc_crowding_distance"):
            with self.subTest(file="off_moo_bench/utils.py", function=name):
                self.assertEqual(ours[name], theirs[name])

    def test_both_upstream_selections_return_the_same_rows(self):
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

        from src.off_moo_selection import get_N_nondominated_index, get_N_nondominated_indices

        rng = np.random.default_rng(7)
        values = rng.random((40, 2))
        fronts = NonDominatedSorting().do(values)
        self.assertGreater(len(fronts), 3)
        for count in (1, len(fronts[0]), len(fronts[0]) + 2, 25, 40):
            with self.subTest(count=count):
                chosen = get_N_nondominated_indices(values, count, fronts=fronts)
                self.assertEqual(len(set(chosen)), count)
                self.assertEqual(sorted(chosen), sorted(get_N_nondominated_index(values, count)))
                self.assertEqual(
                    sorted(chosen), sorted(get_N_nondominated_indices(values, count))
                )


class SelectionTests(unittest.TestCase):
    def test_best_solutions_follow_the_nsga2_selection(self):
        def chosen(values, count):
            return sorted(best_solution_indices(values, count).tolist())

        # Whole fronts first, then the least crowded rows of the last front.
        self.assertEqual(chosen(FRONTS, 2), [0, 2])
        self.assertEqual(chosen(FRONTS, 3), [0, 1, 2])
        self.assertEqual(chosen(FRONTS, 5), [0, 1, 2, 3, 6])
        # Row 5 has the larger crowding distance of the two inner rows.
        self.assertEqual(chosen(FRONTS, 6), [0, 1, 2, 3, 5, 6])
        self.assertEqual(chosen(FRONTS, 7), list(range(7)))
        self.assertEqual(chosen(FRONTS, 50), list(range(7)))
        # The selection does not depend on the scale of an objective.
        self.assertEqual(chosen(FRONTS * [1000.0, 0.001] + [5.0, -3.0], 6), [0, 1, 2, 3, 5, 6])
        # Rows come back in the upstream order: front by front.
        self.assertEqual(best_solution_indices(FRONTS, 5).tolist()[:3], [0, 1, 2])

    def test_repeated_objective_vectors_count_as_fully_crowded(self):
        values = np.vstack((FRONTS, FRONTS[[4]]))
        # The copy of row 4 is passed over although both inner rows are kept.
        self.assertEqual(sorted(best_solution_indices(values, 7).tolist()), [0, 1, 2, 3, 4, 5, 6])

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
        # Half: the first front and one of the two extreme rows of the second
        # one.  Both have an infinite crowding distance; upstream takes the
        # one that its sort puts last.
        np.testing.assert_array_equal(
            percentile_solutions(values, 0.50), values[[3, 4, 5, 7]],
        )
        # As upstream, the number of removed rows is rounded down.
        np.testing.assert_array_equal(percentile_solutions(values[:3], 0.75), values[:3])
        self.assertEqual(len(percentile_solutions(values[:3], 0.50)), 2)
        self.assertEqual(len(percentile_solutions(values[:0], 0.5)), 0)
        # The rows keep their order and their dtype.
        single = values.astype(np.float32)
        kept = percentile_solutions(single, 0.75)
        self.assertEqual(kept.dtype, np.float32)
        np.testing.assert_array_equal(kept, single[[1, 3, 4, 5, 6, 7]])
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
            scores["HVreal_50th"], score_objectives(values[[3, 4, 5, 7]], hv, lower, upper),
        )
        # Rows (1, 5), (2, 3) and (3, 2.5) against the reference point (22, 22).
        self.assertAlmostEqual(
            scores["HVreal_50th"],
            ((22 - 1) * (22 - 5) + (22 - 2) * (5 - 3) + (22 - 3) * (3 - 2.5)) / 100,
        )


class BoundaryClippingTests(unittest.TestCase):
    """Task.predict of upstream main clamps continuous designs before the oracle."""

    def test_continuous_designs_are_clamped_as_upstream_clamps_them(self):
        from src.metrics import clip_continuous_designs

        problem = SimpleNamespace(
            name="re21", n_var=3,
            xl=np.array([0.0, -1.0, 5.0]), xu=np.array([1.0, 1.0, 2.0]),
        )
        designs = np.array([[-0.5, 0.25, 3.0], [1.5, -2.0, 9.0], [np.nan, 2.0, 1.0]])
        # Upstream's _clip_continuous_x: np.clip between min(xl, xu) and max(xl, xu).
        expected = np.clip(designs, [0.0, -1.0, 2.0], [1.0, 1.0, 5.0])
        clipped = clip_continuous_designs(problem, designs)
        np.testing.assert_array_equal(clipped, expected)
        np.testing.assert_array_equal(clipped[:2], [[0.0, 0.25, 3.0], [1.0, -1.0, 5.0]])
        self.assertEqual(clipped.dtype, designs.dtype)
        # A discrete task has no boundary repair upstream.
        discrete = SimpleNamespace(name="bitsp20", n_var=3, xl=problem.xl, xu=problem.xu)
        self.assertIs(clip_continuous_designs(discrete, designs), designs)

    def test_upstream_main_clamps_in_task_predict(self):
        from src.offline_moo_adapter import offline_moo_root

        try:
            source = (offline_moo_root() / "off_moo_bench" / "task.py").read_text(encoding="utf-8")
        except (OSError, RuntimeError) as error:
            self.skipTest(f"Off-MOO-Bench is not available: {error}")
        if "_clip_continuous_x" not in source:
            self.skipTest("The pinned Off-MOO-Bench revision precedes upstream commit 64773b5.")
        for statement in (
            "lb = np.minimum(xl, xu)", "ub = np.maximum(xl, xu)",
            "clipped = np.clip(x_batch, lb, ub)",
        ):
            self.assertIn(statement, source)

    def test_final_evaluation_scores_the_clamped_designs(self):
        from pymoo.core.problem import Problem

        from src.metrics import evaluate_final_candidates

        class Sum(Problem):
            name = "re21"

            def __init__(self):
                super().__init__(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = np.column_stack((x.sum(axis=1), 2.0 - x.sum(axis=1)))

        metrics = candidate_metric_context("re21", None, np.array([[0.0, 0.0], [2.0, 2.0]]))
        designs = np.array([[0.25, 0.5], [1.75, -3.0], [np.inf, 0.5], [0.5, np.nan]])
        evaluation = evaluate_final_candidates(Sum(), designs, metrics)
        # The design outside the box is evaluated at its nearest point of the
        # box; a non-finite design is dropped as upstream drops it.
        np.testing.assert_array_equal(evaluation["candidates"], [[0.25, 0.5], [1.0, 0.0]])
        np.testing.assert_array_equal(evaluation["real_y"], [[0.75, 1.25], [1.0, 1.0]])
        # Objectives that are already evaluated are scored as they are.
        archived = evaluate_final_candidates(
            Sum(), designs[:2], metrics, real_y=np.array([[0.75, 1.25], [0.2, 0.3]]),
        )
        np.testing.assert_array_equal(archived["candidates"], designs[:2])
        np.testing.assert_array_equal(archived["real_y"], [[0.75, 1.25], [0.2, 0.3]])


class _Sum:
    """Builds a continuous problem with f = (x1 + x2, 2 - x1 - x2) on the unit box."""

    @staticmethod
    def problem(name="re21"):
        from pymoo.core.problem import Problem

        class Sum(Problem):
            def __init__(self):
                super().__init__(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.ones(2))
                self.name = name

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = np.column_stack((x.sum(axis=1), 2.0 - x.sum(axis=1)))

        return Sum()

    @staticmethod
    def metrics():
        return candidate_metric_context("re21", None, np.array([[0.0, 0.0], [2.0, 2.0]]))


class SurrogateErrorDesignTests(unittest.TestCase):
    """MSEsur_real compares prediction and truth at the same designs."""

    # The second design leaves the box and is evaluated at (1, 0).
    DESIGNS = np.array([[0.25, 0.5], [1.75, -3.0], [0.5, 0.25]])

    @staticmethod
    def _shifted_truth(designs):
        # A surrogate that is exact up to a shift of 0.1 in both objectives.
        total = np.asarray(designs).sum(axis=1)
        return np.column_stack((total, 2.0 - total)) + 0.1

    def test_the_surrogate_predicts_at_the_clamped_designs(self):
        from src.metrics import evaluate_final_candidates

        asked = []

        def predict(designs):
            asked.append(np.array(designs))
            return self._shifted_truth(designs)

        evaluation = evaluate_final_candidates(
            _Sum.problem(), self.DESIGNS, _Sum.metrics(), surrogate_predict=predict,
        )
        clamped = np.array([[0.25, 0.5], [1.0, 0.0], [0.5, 0.25]])
        self.assertEqual(len(asked), 1)
        np.testing.assert_array_equal(asked[0], clamped)
        np.testing.assert_array_equal(evaluation["candidates"], clamped)
        np.testing.assert_allclose(evaluation["surrogate_y"], evaluation["real_y"] + 0.1)
        # Prediction and truth belong to one design, so only the shift is left.
        # At the design as returned the prediction would be (-1.15, 3.35).
        self.assertAlmostEqual(evaluation["MSEsur_real"], 0.01)

    def test_a_prediction_made_at_a_moved_design_is_not_paired(self):
        from src.metrics import evaluate_final_candidates

        problem, metrics = _Sum.problem(), _Sum.metrics()
        beforehand = self._shifted_truth(self.DESIGNS)
        evaluation = evaluate_final_candidates(
            problem, self.DESIGNS, metrics, surrogate_y=beforehand,
        )
        # The array is not changed in place.
        np.testing.assert_allclose(beforehand[1], [-1.15, 3.35])
        self.assertTrue(np.isnan(evaluation["surrogate_y"][1]).all())
        np.testing.assert_allclose(evaluation["surrogate_y"][[0, 2]], beforehand[[0, 2]])
        self.assertAlmostEqual(evaluation["MSEsur_real"], 0.01)
        # The moved design still counts for the hypervolume.
        self.assertEqual(len(evaluation["real_y"]), 3)
        self.assertEqual(
            evaluation["HVreal"],
            evaluate_final_candidates(problem, self.DESIGNS, metrics)["HVreal"],
        )
        # Inside the box nothing moves and every row is paired.
        inside = self.DESIGNS[[0, 2]]
        paired = evaluate_final_candidates(
            problem, inside, metrics, surrogate_y=self._shifted_truth(inside) + [[0.0, 0.0], [0.2, 0.2]],
        )
        self.assertAlmostEqual(paired["MSEsur_real"], (0.01 + 0.09) / 2)
        with self.assertRaisesRegex(ValueError, "not both"):
            evaluate_final_candidates(
                problem, inside, metrics, surrogate_y=beforehand[:2], surrogate_predict=len,
            )


class UpstreamFilterTests(unittest.TestCase):
    """A solution is left out exactly when the upstream scripts leave it out."""

    @staticmethod
    def _upstream_mask(res_x, res_y):
        # The statements of off_moo_baselines/*/experiment.py.
        visible_masks = np.ones(len(res_y))
        visible_masks[np.where(np.logical_or(np.isinf(res_y), np.isnan(res_y)))[0]] = 0
        visible_masks[np.where(np.logical_or(np.isinf(res_x), np.isnan(res_x)))[0]] = 0
        return np.where(visible_masks == 1)[0]

    def test_the_statements_are_those_of_the_upstream_scripts(self):
        from src.offline_moo_adapter import offline_moo_root

        try:
            root = offline_moo_root() / "off_moo_baselines"
            sources = [
                (root / name / "experiment.py").read_text(encoding="utf-8")
                for name in ("end2end", "multi_head", "multiple_models")
            ]
        except (OSError, RuntimeError) as error:
            self.skipTest(f"Off-MOO-Bench is not available: {error}")
        for source in sources:
            for statement in (
                "visible_masks[np.where(np.logical_or(np.isinf(res_y), np.isnan(res_y)))[0]] = 0",
                "visible_masks[np.where(np.logical_or(np.isinf(res_x), np.isnan(res_x)))[0]] = 0",
                "res_y = res_y[np.where(visible_masks == 1)[0]]",
            ):
                self.assertIn(statement, source)
            # Nothing else is removed before the percentiles and the hypervolume.
            self.assertEqual(source.count("visible_masks["), 2)

    def test_only_non_finite_designs_and_objectives_are_removed(self):
        from unittest.mock import patch

        from src.metrics import evaluate_final_candidates

        problem = SimpleNamespace(name="bitsp20", n_var=2, n_obj=2)
        designs = np.array(
            [[0.0, 1.0], [1.0, 0.0], [np.nan, 1.0], [1.0, 1.0], [0.0, np.inf], [0.5, 0.5]]
        )
        truth = np.array(
            [[0.2, 1.6], [0.6, 1.2], [0.4, 0.4], [np.inf, 0.2], [0.1, 0.1], [1.0, np.nan]]
        )
        # Neither a missing prediction nor an oracle flag removes a solution.
        prediction = np.array(
            [[np.nan, 1.6], [0.7, 1.3], [0.4, 0.4], [0.5, 0.2], [0.1, 0.1], [1.0, 1.0]]
        )
        flags = np.array([True, False, True, True, True, True])
        metrics = _Sum.metrics()
        hv, lower, upper = metrics
        kept = self._upstream_mask(designs, truth)
        np.testing.assert_array_equal(kept, [0, 1])
        with patch(
            "src.offline_moo_adapter.evaluate_offline_moo_objectives_and_feasibility",
            return_value=(truth, flags),
        ):
            evaluation = evaluate_final_candidates(problem, designs, metrics, surrogate_y=prediction)
            asked = []
            predicted = evaluate_final_candidates(
                problem, designs, metrics,
                surrogate_predict=lambda x: asked.append(np.array(x)) or prediction[kept],
            )
        for result in (evaluation, predicted):
            np.testing.assert_array_equal(result["candidates"], designs[kept])
            np.testing.assert_array_equal(result["real_y"], truth[kept])
            self.assertEqual(result["HVreal"], score_objectives(truth[kept], hv, lower, upper))
            self.assertEqual(
                {name: result[name] for name in HV_PERCENTILES},
                score_percentiles(truth[kept], hv, lower, upper),
            )
            # The error uses the one row with a finite prediction.
            self.assertAlmostEqual(result["MSEsur_real"], 0.01)
        # The predictor is never asked at a design that is dropped.
        np.testing.assert_array_equal(asked, [designs[kept]])

    def test_a_surrogate_without_a_finite_prediction_keeps_the_hypervolume(self):
        from src.metrics import evaluate_final_candidates

        problem, metrics = _Sum.problem(), _Sum.metrics()
        designs = np.array([[0.25, 0.5], [0.5, 0.25]])
        reference = evaluate_final_candidates(problem, designs, metrics)
        for prediction in (np.full((2, 2), np.nan), np.full((2, 2), 1e200)):
            evaluation = evaluate_final_candidates(
                problem, designs, metrics, surrogate_predict=lambda x: prediction,
            )
            self.assertTrue(np.isnan(evaluation["MSEsur_real"]))
            self.assertEqual(evaluation["HVreal"], reference["HVreal"])
            self.assertEqual(len(evaluation["candidates"]), 2)


class _TrueObjectives:
    """True objectives of a design: the design itself plus ``shift``.

    The designs of the tests equal their stored objectives, so the rows can be
    told apart and ``shift=0`` is a task whose stored values are the true ones.
    """

    @staticmethod
    def problem(shift=0.0, without=None):
        from pymoo.core.problem import Problem

        class Shifted(Problem):
            def __init__(self):
                super().__init__(n_var=2, n_obj=2, xl=np.zeros(2), xu=np.full(2, 10.0))

            def _evaluate(self, x, out, *args, **kwargs):
                values = np.asarray(x, dtype=float) + shift
                if without is not None:
                    values[np.isclose(x, without).all(axis=1)] = np.inf
                out["F"] = values

        return Shifted()


class DBestTests(unittest.TestCase):
    @staticmethod
    def _data():
        stored = np.vstack((FRONTS, [[np.nan, 1.0]]))
        return {
            "y_offline": stored,
            "X_offline": np.nan_to_num(stored, nan=0.5),
            # Bounds of the official training and test objectives.
            "metric_reference_values": np.array([[0.0, 0.0], [1.0, 7.8250663], [0.5, 0.5]]),
            "offline_indices": np.arange(8),
        }

    def test_d_best_selects_the_best_stored_offline_objectives(self):
        scored = d_best.score_subset("zdt1", self._data(), 5, _TrueObjectives.problem())
        hv, lower, upper = candidate_metric_context(
            "zdt1", None, self._data()["metric_reference_values"],
        )
        np.testing.assert_allclose(scored["normalized_ref"], [2.2, 2.2])
        self.assertEqual(scored["selected_count"], 5)
        best = FRONTS[[0, 1, 2, 3, 6]]
        # Stored values that are the true ones: both hypervolumes agree.
        self.assertEqual(scored["HVreal"], score_objectives(best, hv, lower, upper))
        self.assertEqual(scored["HVreal_stored"], scored["HVreal"])
        # As in the Off-MOO-Bench tables: the one D(best) hypervolume at every
        # percentile, not the hypervolume left after its best rows are removed.
        self.assertEqual({scored[name] for name in HV_COLUMNS}, {scored["HVreal"]})
        self.assertLess(
            score_percentiles(best, hv, lower, upper)["HVreal_50th"], scored["HVreal"]
        )
        # With fewer offline rows than requested, every finite row is kept.
        everything = d_best.score_subset("zdt1", self._data(), 100, _TrueObjectives.problem())
        self.assertEqual(everything["selected_count"], 7)

    def test_rows_are_written_once_per_optimization_seed_and_resumed(self):
        args = SimpleNamespace(n_gen=100, pop_size=100, output_size=5)
        rows = d_best.build_rows(
            "zdt1", 8, 3, [1, 2], self._data(), args, _TrueObjectives.problem()
        )
        self.assertEqual([row["opt_seed"] for row in rows], [1, 2])
        self.assertEqual({row["method"] for row in rows}, {D_BEST_METHOD})
        self.assertEqual({row["status"] for row in rows}, {"success"})
        self.assertEqual(len({row["HVreal"] for row in rows}), 1)
        self.assertEqual(json.loads(rows[0]["hv_reference_point_normalized"]), [2.2, 2.2])
        self.assertEqual((rows[0]["lhs_seed"], rows[0]["training_size"]), (3, 8))

        from experiments.result_recording import append_csv_rows

        with tempfile.TemporaryDirectory() as directory:
            path = d_best.result_path(directory)
            self.assertEqual(path, Path(directory) / "results" / "results_d_best.csv")
            self.assertEqual(d_best.read_success_keys(path), set())
            failed = dict(rows[1], opt_seed=3, status="failed", HVreal="")
            stale = dict(rows[1], opt_seed=4, hv_reference_point_normalized="[1.1, 1.1]")
            append_csv_rows(path, d_best.RESULT_FIELDS, [*rows, failed, stale])
            keys = d_best.read_success_keys(path)
            self.assertEqual(
                keys,
                {(d_best.PROTOCOL_VERSION, "zdt1", 100, 100, 8, 3, seed, 5) for seed in (1, 2)},
            )

    def test_d_best_is_scored_by_the_true_objective_function(self):
        data = self._data()
        hv, lower, upper = candidate_metric_context(
            "zdt1", None, data["metric_reference_values"],
        )
        # True objectives 0.1 above the stored ones; one selected design fails.
        problem = _TrueObjectives.problem(shift=0.1, without=FRONTS[0])
        scored = d_best.score_subset("zdt1", data, 5, problem)
        best = FRONTS[[0, 1, 2, 3, 6]]
        # The five designs are selected by their stored values and evaluated;
        # the one without a finite value is left out, as it is for a method.
        self.assertEqual((scored["selected_count"], scored["evaluated_count"]), (5, 4))
        expected = score_objectives(best[1:] + 0.1, hv, lower, upper)
        for column in HV_COLUMNS:
            self.assertAlmostEqual(scored[column], expected)
        # The number of Off-MOO-Bench, the hypervolume of the stored values.
        self.assertEqual(scored["HVreal_stored"], score_objectives(best, hv, lower, upper))
        self.assertLess(scored["HVreal"], scored["HVreal_stored"])

        args = SimpleNamespace(n_gen=100, pop_size=100, output_size=5)
        row = d_best.build_rows("zdt1", 8, 3, [1], data, args, problem)[0]
        self.assertEqual(row["status"], "success")
        self.assertEqual({row[column] for column in HV_COLUMNS}, {scored["HVreal"]})
        self.assertEqual(row["HVreal_stored"], scored["HVreal_stored"])
        self.assertEqual(
            (row["submitted_solution_count"], row["number_of_feasible_solutions"]), (5, 4)
        )
        self.assertIn("HVreal_stored", d_best.RESULT_FIELDS)
        self.assertNotIn("HVreal_reevaluated", d_best.RESULT_FIELDS)

        class Broken(type(problem)):
            def _evaluate(self, x, out, *args, **kwargs):
                raise RuntimeError("no oracle")

        # Without the true evaluation there is no D(best): the row fails, and
        # a failed row is run again by --resume.
        for unusable, reason in ((Broken(), "no oracle"), (None, "needs the problem")):
            row = d_best.build_rows("zdt1", 8, 3, [1], data, args, unusable)[0]
            self.assertEqual(row["status"], "failed")
            self.assertIn(reason, row["error_message"])
            self.assertNotIn("HVreal", row)

    def test_a_subset_without_finite_objectives_is_recorded_as_failed(self):
        data = dict(self._data(), y_offline=np.full((3, 2), np.nan))
        args = SimpleNamespace(n_gen=100, pop_size=100, output_size=5)
        rows = d_best.build_rows("zdt1", 3, 1, [1], data, args, _TrueObjectives.problem())
        self.assertEqual(rows[0]["status"], "failed")
        self.assertIn("ValueError", rows[0]["error_message"])


if __name__ == "__main__":
    unittest.main()
