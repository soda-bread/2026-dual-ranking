"""Hypervolume evaluation that follows Off-MOO-Bench.

Objectives are min-max normalized with the bounds of the official data, and
the reference point is the normalized upstream nadir point times 2.2, as in
``off_moo_bench.evaluation.metrics.hv`` and the upstream experiment scripts.
Like them, a returned set is scored three times: all of it (100th percentile),
and what is left after its best 25% and its best 50% are removed.  The rows to
remove are chosen by the upstream functions in ``src.off_moo_selection``.
"""

from __future__ import annotations

import json

import numpy as np
from pymoo.indicators.hv import HV
from sklearn.metrics import mean_squared_error

from src.problem_specs import PROBLEM_SPECS, canonical_problem_name, get_nadir_point


# ``off_moo_bench.evaluation.metrics.hv`` multiplies the normalized nadir
# point by this factor before it builds the pymoo indicator.
HV_REFERENCE_SCALE = 2.2
# Result columns of the 75th and 50th percentile hypervolume, with the share
# of a returned set that is kept after its best solutions are removed.
HV_PERCENTILES = {"HVreal_75th": 0.75, "HVreal_50th": 0.50}
HV_COLUMNS = ("HVreal", *HV_PERCENTILES)


class _MoleculeHV(HV):
    """Upstream drops Molecule rows whose normalized objectives are all one."""

    def do(self, F, *args, **kwargs):
        F = np.asarray(F, dtype=float)
        return super().do(F[~np.all(F == 1.0, axis=1)], *args, **kwargs)


def hv_reference_point(problem_name, obj_min, obj_max, nadir_point=None):
    """Return the Off-MOO-Bench reference point in normalized objective space."""

    nadir = (
        get_nadir_point(problem_name)
        if nadir_point is None
        else np.asarray(nadir_point, dtype=float).reshape(-1)
    )
    obj_min = np.asarray(obj_min, dtype=float).reshape(-1)
    obj_max = np.asarray(obj_max, dtype=float).reshape(-1)
    if not (nadir.shape == obj_min.shape == obj_max.shape):
        raise ValueError(
            f"Nadir point and objective bounds of '{problem_name}' must have the "
            f"same length; got {nadir.shape}, {obj_min.shape} and {obj_max.shape}."
        )
    return HV_REFERENCE_SCALE * normalize_objectives(nadir[None], obj_min, obj_max)[0]


def hv_reference_is_current(problem_name, recorded_reference, objective_min, objective_max):
    """Check that a saved HV used the Off-MOO-Bench reference for its bounds."""

    name = canonical_problem_name(problem_name)
    spec = PROBLEM_SPECS.get(name)
    if spec is None:
        return False
    try:
        point, lower, upper = (
            np.asarray(json.loads(value), dtype=float)
            for value in (recorded_reference, objective_min, objective_max)
        )
    except (TypeError, ValueError):
        return False
    shape = (spec.n_obj,)
    if point.shape != shape or lower.shape != shape or upper.shape != shape:
        return False
    if not (np.isfinite([point, lower, upper]).all() and np.all(upper > lower)):
        return False
    expected = hv_reference_point(name, lower, upper)
    return bool(np.allclose(point, expected, rtol=1e-9, atol=1e-12))


def evaluation_references_are_current(row):
    return hv_reference_is_current(
        row["problem"],
        row.get("hv_reference_point_normalized"),
        row.get("objective_min"),
        row.get("objective_max"),
    )


def _finite_objective_rows(objective_values):
    if objective_values is None:
        return None
    values = np.asarray(objective_values, dtype=float)
    if values.ndim != 2:
        raise ValueError("objective_values must be a 2D array.")
    values = values[np.all(np.isfinite(values), axis=1)]
    return values if len(values) else None


def _objective_bounds_from_values(objective_values):
    values = _finite_objective_rows(objective_values)
    if values is None:
        return None, None
    return np.min(values, axis=0), np.max(values, axis=0)


def _problem_point(problem, method_name):
    method = getattr(problem, method_name, None)
    if method is None:
        return None
    try:
        value = method()
    except (NotImplementedError, TypeError, ValueError, FileNotFoundError):
        return None
    if value is None:
        return None
    value = np.asarray(value, dtype=float).reshape(-1)
    return value if np.all(np.isfinite(value)) else None


def get_problem_y_bounds(problem_name, problem=None, objective_values=None, n_var=None):
    """Return the min-max bounds used for metric normalization.

    The bounds of the supplied objective matrix are authoritative.  Official
    pool runs pass the official training and test objectives, the data that
    Off-MOO-Bench uses for its min-max normalization.  Problem ideal/nadir
    points are only a fallback for callers that do not provide a matrix.
    """

    obj_min, obj_max = _objective_bounds_from_values(objective_values)
    if obj_min is None and problem is not None:
        obj_min = _problem_point(problem, "get_ideal_point")
        obj_max = _problem_point(problem, "get_nadir_point")
    if obj_min is None or obj_max is None:
        raise ValueError(
            f"Objective normalization bounds require offline objective values "
            f"for problem '{problem_name}'."
        )
    if obj_min.shape != obj_max.shape:
        raise ValueError("Objective minimum and maximum shapes do not match.")
    scale = obj_max - obj_min
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError(
            f"Every objective must have a positive finite offline-data range; "
            f"got ranges {scale} for '{problem_name}'."
        )
    return obj_min, obj_max


def normalize_objectives(values, obj_min, obj_max):
    values = np.asarray(values, dtype=float)
    obj_min = np.asarray(obj_min, dtype=float)
    obj_max = np.asarray(obj_max, dtype=float)
    if values.ndim != 2 or values.shape[1] != obj_min.shape[0]:
        raise ValueError(
            f"Expected objective array with {obj_min.shape[0]} columns; "
            f"received shape {values.shape}."
        )
    return (values - obj_min) / (obj_max - obj_min)


def mse_or_nan(y_true, y_pred):
    """Compute raw-space MSE on complete paired objectives, as in QI-distortion."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0 or y_pred.size == 0:
        return float("nan")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"MSE arrays must have the same shape: {y_true.shape} and {y_pred.shape}.")
    value = float(mean_squared_error(y_true, y_pred))
    if not np.isfinite(value):
        raise ValueError("MSE must be finite.")
    return value


def get_metrics(
    problem_name, problem, n_var=None, n_obj=None, objective_values=None, nadir_point=None,
):
    """Construct the Off-MOO-Bench hypervolume for one problem."""

    obj_min, obj_max = get_problem_y_bounds(
        problem_name,
        problem=problem,
        objective_values=objective_values,
        n_var=n_var,
    )
    ref_point = hv_reference_point(problem_name, obj_min, obj_max, nadir_point)
    indicator = _MoleculeHV if canonical_problem_name(problem_name) == "molecule" else HV
    return indicator(ref_point=ref_point), obj_min, obj_max, ref_point


def candidate_metric_context(problem_name, problem, objective_values=None, *, nadir_point=None):
    hv, obj_min, obj_max, _ = get_metrics(
        problem_name, problem, objective_values=objective_values, nadir_point=nadir_point,
    )
    return hv, obj_min, obj_max


def score_objectives(values, hv, obj_min, obj_max):
    """Hypervolume of true objective vectors under the shared evaluation bounds."""
    if not len(values):
        return np.nan
    return float(hv.do(normalize_objectives(values, obj_min, obj_max)))


def best_solution_indices(objective_values, count):
    """Rows of the best ``count`` solutions, as Off-MOO-Bench selects them.

    The upstream function takes fronts in non-dominated order, then the least
    crowded members of the last front, where repeated objective vectors count
    as fully crowded.  Off-MOO-Bench uses this selection on the training data
    for D(best), the reference it reports next to the methods, and on a
    returned set to remove its best solutions before the 75th and 50th
    percentile hypervolume.  Rows come back in the upstream order.
    """

    from src.off_moo_selection import get_N_nondominated_index

    values = np.asarray(objective_values)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Selection needs a nonempty finite 2D objective matrix.")
    count = int(count)
    if count < 1:
        raise ValueError("Selection must keep at least one solution.")
    return np.asarray(get_N_nondominated_index(values, count), dtype=np.intp)


def percentile_solutions(objective_values, quantile):
    """Objective vectors left after the best ``1 - quantile`` share is removed.

    This is ``get_quantile_solutions`` of the Off-MOO-Bench experiment scripts.
    """

    from src.off_moo_selection import get_quantile_solutions

    if not 0.0 < quantile < 1.0:
        raise ValueError("The kept share must lie strictly between zero and one.")
    return get_quantile_solutions(np.asarray(objective_values), quantile)


def score_percentiles(values, hv, obj_min, obj_max):
    """The 75th and 50th percentile hypervolume of true objective vectors."""
    return {
        name: score_objectives(percentile_solutions(values, quantile), hv, obj_min, obj_max)
        for name, quantile in HV_PERCENTILES.items()
    }


def clip_continuous_designs(problem, designs):
    """Designs of a continuous task inside the problem bounds.

    ``Task.predict`` of Off-MOO-Bench (upstream commit 64773b5, 2026-12-01)
    clamps the designs of a continuous task into ``[xl, xu]`` before it
    queries the true objective function.  This is its ``_clip_continuous_x``.
    The designs of a discrete task are passed on as they are.
    """

    from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS

    lower, upper = getattr(problem, "xl", None), getattr(problem, "xu", None)
    if getattr(problem, "name", None) in DISCRETE_BENCHMARK_PROBLEMS or lower is None or upper is None:
        return designs
    return np.clip(designs, np.minimum(lower, upper), np.maximum(lower, upper))


def evaluate_final_candidates(problem, candidates, metrics, *, surrogate_y=None, real_y=None):
    """Evaluate a live run or score the already evaluated objectives of an archive.

    A live run is evaluated as Off-MOO-Bench evaluates a returned set:
    continuous designs are clamped to the problem bounds first, and the
    clamped designs are the candidates that this function returns.
    """
    hv, obj_min, obj_max = metrics
    finite_designs = None
    if candidates is not None or real_y is None:
        candidates = np.asarray(candidates, dtype=float)
        if candidates.ndim != 2 or candidates.shape[1] != int(problem.n_var) or not len(candidates):
            raise ValueError("Final candidates must be a nonempty decision matrix.")
        # Upstream drops the rows with a non-finite design as it returned them.
        finite_designs = np.isfinite(candidates).all(axis=1)

    feasible = None
    if real_y is None:
        from src.offline_moo_adapter import evaluate_offline_moo_objectives_and_feasibility

        candidates = clip_continuous_designs(problem, candidates)
        real_y, feasible = evaluate_offline_moo_objectives_and_feasibility(problem, candidates)
    real_y = np.atleast_2d(real_y)
    count = len(real_y) if candidates is None else len(candidates)
    expected_shape = (count, len(obj_min))
    if real_y.shape != expected_shape:
        raise ValueError(f"Expected real objectives of shape {expected_shape}, got {real_y.shape}.")
    valid = np.isfinite(real_y).all(axis=1)
    if finite_designs is not None:
        valid &= finite_designs
    if surrogate_y is not None:
        surrogate_y = np.atleast_2d(np.asarray(surrogate_y, dtype=float))
        if surrogate_y.shape != expected_shape:
            raise ValueError(f"Expected surrogate objectives of shape {expected_shape}, got {surrogate_y.shape}.")
        valid &= np.isfinite(surrogate_y).all(axis=1)
    if feasible is not None:
        feasible = np.asarray(feasible, dtype=bool).reshape(-1)
        if len(feasible) != count:
            raise ValueError("Feasibility flags must match the number of candidates.")
        valid &= feasible
    if candidates is not None:
        candidates = candidates[valid]
    real_y = real_y[valid]
    hv_real = score_objectives(real_y, hv, obj_min, obj_max)
    mse = np.nan
    if surrogate_y is not None:
        surrogate_y = surrogate_y[valid]
        mse = mse_or_nan(real_y, surrogate_y)
    return {
        "candidates": candidates, "real_y": real_y, "surrogate_y": surrogate_y,
        "MSEsur_real": mse, "HVreal": hv_real,
        **score_percentiles(real_y, hv, obj_min, obj_max),
        "objective_min": obj_min, "objective_max": obj_max,
        "normalized_ref": hv.ref_point,
    }
