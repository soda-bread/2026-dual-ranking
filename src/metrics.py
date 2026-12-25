"""HV and IGD+ in the shared offline-data normalized objective space."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from moocore import is_nondominated
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from sklearn.metrics import mean_squared_error

from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS, PROBLEM_SPECS, canonical_problem_name


_QI_REFERENCE_PATH = Path(__file__).with_name("reference_fronts") / "qi_benchmark_fronts_v1"
_POOL_REFERENCE_PROBLEMS = {"vlmop3", "mo-portfolio"}
_NORMALIZED_HV_REFERENCE = 1.1
# Verified point-for-point, including multiplicity, against the previous protocol.
_QI_EQUIVALENT_LEGACY_FRONTS = {
    "zdt1", "zdt2", "zdt4", "zdt6", "vlmop2",
    "dtlz1", "dtlz2", "dtlz3", "dtlz4",
    "re21", "re22", "re23", "re24", "re25", "re36",
}


@lru_cache(maxsize=1)
def _qi_reference_manifest():
    return json.loads(_QI_REFERENCE_PATH.with_suffix(".json").read_text(encoding="utf-8"))["fronts"]


def qi_igd_plus_source(problem_name):
    reference = _qi_reference_manifest().get(canonical_problem_name(problem_name))
    return f"qi_benchmark_pf_sha256:{reference['sha256']}" if reference else None


def igd_plus_reference_is_current(problem_name, recorded_source):
    """Check whether a saved IGD+ uses the current or an equivalent legacy front."""

    name = canonical_problem_name(problem_name)
    if name in _POOL_REFERENCE_PROBLEMS:
        return recorded_source in {
            "official_training_pool_non_dominated_front", "offline_non_dominated_front",
        }
    expected = qi_igd_plus_source(name)
    return (
        expected is None
        or recorded_source == expected
        or (name in _QI_EQUIVALENT_LEGACY_FRONTS and recorded_source == "problem_pareto_front")
    )


def normalized_hv_reference_point(n_obj):
    return np.full(n_obj, _NORMALIZED_HV_REFERENCE)


def hv_reference_is_current(problem_name, recorded_reference):
    """Check whether a saved result used the current normalized HV reference."""
    spec = PROBLEM_SPECS.get(canonical_problem_name(problem_name))
    if spec is None:
        return False
    try:
        point = np.asarray(json.loads(recorded_reference), dtype=float)
    except (TypeError, ValueError):
        return False
    return np.array_equal(point, normalized_hv_reference_point(spec.n_obj))


def evaluation_references_are_current(row):
    problem = row["problem"]
    return hv_reference_is_current(problem, row.get("hv_reference_point_normalized")) and (
        igd_plus_reference_is_current(problem, row.get("igdplus_reference_source"))
    )


@lru_cache(maxsize=None)
def _load_qi_reference(name):
    metadata = _qi_reference_manifest()[name]
    with np.load(_QI_REFERENCE_PATH.with_suffix(".npz"), allow_pickle=False) as archive:
        front = np.ascontiguousarray(archive[name], dtype="<f8")
    if (
        front.shape != (metadata["rows"], metadata["objectives"])
        or hashlib.sha256(front.tobytes()).hexdigest() != metadata["sha256"]
    ):
        raise ValueError(f"IGD+ reference checksum or shape mismatch for '{name}'.")
    front.setflags(write=False)
    return front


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

    Offline-data bounds are authoritative, matching the paper's normalization
    protocol. Problem ideal/nadir points are only a fallback for callers that
    do not provide the offline objective matrix.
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


def _simplex_reference_directions(n_obj, n_partitions=24):
    """Create deterministic simplex-lattice directions without extra state."""

    if n_obj == 2:
        first = np.arange(n_partitions + 1, dtype=float)
        return np.column_stack([first, n_partitions - first]) / n_partitions
    if n_obj == 3:
        directions = [
            (i, j, n_partitions - i - j)
            for i in range(n_partitions + 1)
            for j in range(n_partitions + 1 - i)
        ]
        return np.asarray(directions, dtype=float) / n_partitions
    return None


def _call_pareto_front(method, n_obj):
    """Handle both zero-argument and ref-dir based pymoo PF APIs."""

    try:
        front = method()
        if front is not None:
            return front
    except (NotImplementedError, TypeError, ValueError, FileNotFoundError):
        pass

    ref_dirs = _simplex_reference_directions(n_obj)
    if ref_dirs is None:
        return None
    for args, kwargs in (
        ((ref_dirs,), {}),
        ((), {"ref_dirs": ref_dirs}),
        ((), {"n_pareto_points": len(ref_dirs)}),
    ):
        try:
            return method(*args, **kwargs)
        except (NotImplementedError, TypeError, ValueError, FileNotFoundError):
            continue
    return None


def _problem_reference_front(problem):
    for method_name in ("pareto_front", "get_pareto_front"):
        method = getattr(problem, method_name, None)
        if method is None or not callable(method):
            continue
        front = _call_pareto_front(method, int(getattr(problem, "n_obj", 0)))
        front = _finite_objective_rows(front)
        if front is not None:
            return front, "problem_pareto_front"
    return None, None


def get_reference_front(
    problem, objective_values, fallback_reference_values=None, *, problem_name=None
):
    """Use the QI front when available and an offline ND front otherwise.

    Official-pool experiments use the full training pool for the VLMOP3 and
    MO-Portfolio reference sets, shared across methods, seeds, and sample sizes.
    """

    expected_n_obj = int(getattr(problem, "n_obj", 0))
    if problem_name is None:
        problem_name = getattr(problem, "name", None)
        if callable(problem_name):
            problem_name = problem_name()
    name = canonical_problem_name(problem_name)
    if name in DISCRETE_BENCHMARK_PROBLEMS and fallback_reference_values is not None:
        from src.discrete_benchmark import official_training_front_indices

        indices = official_training_front_indices(name)
        front = np.asarray(fallback_reference_values, dtype=float)[indices]
        return front, "official_training_pool_non_dominated_front"
    source = qi_igd_plus_source(name)
    if source is not None:
        front = _load_qi_reference(name)
        if front.shape[1] != expected_n_obj:
            raise ValueError(f"QI IGD+ front for '{name}' requires {front.shape[1]} objectives.")
        return front, source

    if name not in _POOL_REFERENCE_PROBLEMS:
        front, source = _problem_reference_front(problem)
        if front is not None and front.shape[1] == expected_n_obj:
            return front, source

    values = _finite_objective_rows(
        fallback_reference_values
        if fallback_reference_values is not None
        else objective_values
    )
    if values is None:
        raise ValueError("IGD+ requires a problem Pareto front or offline objectives.")
    if name in _POOL_REFERENCE_PROBLEMS:
        # These two- and three-objective pools only need the first front.
        # Keep repeated points because their multiplicity contributes to IGD+.
        front = values[is_nondominated(values, keep_weakly=True)]
    else:
        indices = NonDominatedSorting().do(values, only_non_dominated_front=True)
        front = values[np.asarray(indices, dtype=int)]
    source = (
        "official_training_pool_non_dominated_front"
        if fallback_reference_values is not None
        else "offline_non_dominated_front"
    )
    return front, source


def get_metrics(problem_name, problem, n_var=None, n_obj=None, objective_values=None):
    """Construct HV with the same fixed normalized reference as QI-distortion."""

    obj_min, obj_max = get_problem_y_bounds(
        problem_name,
        problem=problem,
        objective_values=objective_values,
        n_var=n_var,
    )
    ref_point = normalized_hv_reference_point(len(obj_min))
    hv = HV(ref_point=ref_point)
    return hv, obj_min, obj_max, ref_point


def get_igd_plus(
    problem,
    obj_min,
    obj_max,
    objective_values,
    fallback_reference_values=None,
    *,
    problem_name=None,
):
    """Construct IGD+ in the same normalized objective space as HV."""

    reference_front, source = get_reference_front(
        problem,
        objective_values,
        fallback_reference_values=fallback_reference_values,
        problem_name=problem_name,
    )
    normalized_front = normalize_objectives(reference_front, obj_min, obj_max)
    return IGDPlus(normalized_front), source


def candidate_metric_context(problem_name, problem, objective_values=None, fallback_reference_values=None):
    hv, obj_min, obj_max, _ = get_metrics(problem_name, problem, objective_values=objective_values)
    igd_plus, source = get_igd_plus(
        problem, obj_min, obj_max, objective_values,
        fallback_reference_values=fallback_reference_values, problem_name=problem_name,
    )
    return hv, igd_plus, source, obj_min, obj_max


def score_objectives(values, hv, igd_plus, obj_min, obj_max):
    """Score true objective vectors using the shared evaluation bounds."""
    if not len(values):
        return np.nan, np.nan
    normalized = normalize_objectives(values, obj_min, obj_max)
    igd = float(igd_plus.do(normalized)) if igd_plus is not None else np.nan
    return float(hv.do(normalized)), igd


def evaluate_final_candidates(problem, candidates, metrics, *, surrogate_y=None, real_y=None):
    """Evaluate a live run or score the already evaluated objectives of an archive."""
    hv, igd_plus, source, obj_min, obj_max = metrics
    if candidates is not None or real_y is None:
        candidates = np.asarray(candidates, dtype=float)
        if candidates.ndim != 2 or candidates.shape[1] != int(problem.n_var) or not len(candidates):
            raise ValueError("Final candidates must be a nonempty decision matrix.")

    feasible = None
    if real_y is None:
        from src.offline_moo_adapter import evaluate_offline_moo_objectives_and_feasibility

        real_y, feasible = evaluate_offline_moo_objectives_and_feasibility(problem, candidates)
    real_y = np.atleast_2d(real_y)
    count = len(real_y) if candidates is None else len(candidates)
    expected_shape = (count, len(obj_min))
    if real_y.shape != expected_shape:
        raise ValueError(f"Expected real objectives of shape {expected_shape}, got {real_y.shape}.")
    valid = np.isfinite(real_y).all(axis=1)
    if candidates is not None:
        valid &= np.isfinite(candidates).all(axis=1)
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
    hv_real, igd_real = score_objectives(real_y, hv, igd_plus, obj_min, obj_max)
    mse = np.nan
    if surrogate_y is not None:
        surrogate_y = surrogate_y[valid]
        mse = mse_or_nan(real_y, surrogate_y)
    return {
        "candidates": candidates, "real_y": real_y, "surrogate_y": surrogate_y,
        "MSEsur_real": mse, "HVreal": hv_real,
        "IGDplus": igd_real,
        "objective_min": obj_min, "objective_max": obj_max,
        "normalized_ref": hv.ref_point, "igd_source": source,
    }
