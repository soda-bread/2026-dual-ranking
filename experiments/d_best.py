#!/usr/bin/env python3
"""Score D(best), the Off-MOO-Bench reference entry, on every offline subset.

D(best) is not an optimizer.  It is the best solutions that are already in the
offline dataset: Off-MOO-Bench applies the NSGA-II selection to the training
objectives, keeps as many solutions as every method returns, and reports their
hypervolume next to the methods.  Here the dataset is the N-row offline subset
that every method is trained on, and the stored objective values are scored
with the same normalization bounds and reference point as the methods.

``HVreal_reevaluated`` is the hypervolume of the same designs when the true
objective function evaluates them, as it evaluates the solutions of a method.
On the MO-NAS tasks the stored values are not the values of that function.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.method_registry import D_BEST_METHOD  # noqa: E402
from src.problem_specs import PROBLEM_SPECS, canonical_problem_name  # noqa: E402


PROTOCOL_VERSION = "d_best_v4_offline_subset_one_hv_with_reevaluation"
REEVALUATED_HV = "HVreal_reevaluated"
RESULT_FIELDS = (
    "problem", "method", "dataset_source", "protocol_version",
    "configured_n_gen", "configured_pop_size", "training_size",
    "offline_sample_size", "offline_seed", "lhs_seed", "opt_seed",
    "subset_indices_hash", "MSEsur_real", "HVreal", "HVreal_75th", "HVreal_50th",
    REEVALUATED_HV, "reevaluated_solution_count",
    "objective_normalization_source", "objective_min", "objective_max",
    "hv_reference_point_normalized", "final_output_target",
    "submitted_solution_count", "number_of_feasible_solutions",
    "status", "error_message",
)
_KEY_FIELDS = (
    "protocol_version", "problem", "configured_n_gen", "configured_pop_size",
    "training_size", "offline_seed", "opt_seed", "final_output_target",
)


def _csv(value, cast=str):
    if value is None:
        return None
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def result_path(output_dir):
    from experiments.result_recording import D_BEST_RESULT_NAME, result_path as method_result_path

    return method_result_path(output_dir, D_BEST_RESULT_NAME)


def _key(row):
    return (
        str(row["protocol_version"]),
        str(row["problem"]),
        *(int(float(row[name])) for name in _KEY_FIELDS[2:]),
    )


def read_success_keys(path):
    """Keys of saved D(best) rows that used the current HV reference point."""

    from src.metrics import HV_COLUMNS, evaluation_references_are_current

    path = Path(path)
    if not path.is_file():
        return set()
    keys = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "success" or not evaluation_references_are_current(row):
                continue
            try:
                if np.isfinite([float(row[name]) for name in HV_COLUMNS]).all():
                    keys.add(_key(row))
            except (KeyError, TypeError, ValueError):
                continue
    return keys


def score_subset(problem, data, output_size, true_problem=None):
    """Return the D(best) hypervolume of one offline subset and its context.

    With ``true_problem``, the problem object that evaluates the solutions of
    the methods, the selected designs are also evaluated by it and scored by
    the shared evaluator (``HVreal_reevaluated``).
    """

    from src.metrics import (
        HV_COLUMNS,
        best_solution_indices,
        candidate_metric_context,
        evaluate_final_candidates,
        score_objectives,
    )

    stored = np.asarray(data["y_offline"], dtype=float)
    finite = np.isfinite(stored).all(axis=1)
    stored = stored[finite]
    rows = best_solution_indices(stored, output_size)
    selected = stored[rows]
    hv, obj_min, obj_max = candidate_metric_context(
        problem, None, data["metric_reference_values"],
    )
    reevaluated = {REEVALUATED_HV: np.nan, "reevaluated_count": 0, "reevaluation_error": ""}
    if true_problem is not None:
        try:
            designs = np.asarray(data["X_offline"], dtype=float)[finite][rows]
            evaluation = evaluate_final_candidates(
                true_problem, designs, (hv, obj_min, obj_max),
            )
            reevaluated[REEVALUATED_HV] = evaluation["HVreal"]
            reevaluated["reevaluated_count"] = len(evaluation["real_y"])
        except Exception as error:  # the stored-value D(best) stays valid
            reevaluated["reevaluation_error"] = f"{type(error).__name__}: {error}"
    return {
        **reevaluated,
        # Off-MOO-Bench computes one D(best) hypervolume and enters it in the
        # 100th, 75th and 50th percentile tables alike (process_results.py);
        # it does not remove the best rows of D(best) for a percentile.
        **dict.fromkeys(HV_COLUMNS, score_objectives(selected, hv, obj_min, obj_max)),
        "objective_min": obj_min,
        "objective_max": obj_max,
        "normalized_ref": hv.ref_point,
        "selected_count": len(selected),
    }


def build_rows(problem, training_size, offline_seed, opt_seeds, data, args, true_problem=None):
    from src.metrics import HV_COLUMNS

    indices = np.ascontiguousarray(data["offline_indices"], dtype=np.int64)
    row = {
        "problem": problem,
        "method": D_BEST_METHOD,
        "dataset_source": "official_pool",
        "protocol_version": PROTOCOL_VERSION,
        "configured_n_gen": int(args.n_gen),
        "configured_pop_size": int(args.pop_size),
        "training_size": int(training_size),
        "offline_sample_size": int(training_size),
        "offline_seed": int(offline_seed),
        "lhs_seed": int(offline_seed),
        "subset_indices_hash": hashlib.sha256(indices.tobytes()).hexdigest(),
        "MSEsur_real": "",
        "objective_normalization_source": "official_train_test_pool_evaluation_only",
        "final_output_target": int(args.output_size),
        "error_message": "",
    }
    try:
        scored = score_subset(problem, data, args.output_size, true_problem)
        if not np.isfinite([scored[name] for name in HV_COLUMNS]).all():
            raise ValueError("D(best) hypervolume is not finite.")
        reevaluated = scored[REEVALUATED_HV]
        row.update({
            **{name: scored[name] for name in HV_COLUMNS},
            REEVALUATED_HV: reevaluated if np.isfinite(reevaluated) else "",
            "reevaluated_solution_count": (
                scored["reevaluated_count"] if true_problem is not None else ""
            ),
            # A failed re-evaluation leaves the stored-value D(best) a success.
            "error_message": (
                f"re-evaluation: {scored['reevaluation_error']}"
                if scored["reevaluation_error"] else ""
            ),
            "objective_min": json.dumps(scored["objective_min"].tolist()),
            "objective_max": json.dumps(scored["objective_max"].tolist()),
            "hv_reference_point_normalized": json.dumps(scored["normalized_ref"].tolist()),
            "submitted_solution_count": scored["selected_count"],
            "number_of_feasible_solutions": scored["selected_count"],
            "status": "success",
        })
    except Exception as error:  # one bad subset must not stop the sweep
        row.update({"status": "failed", "error_message": f"{type(error).__name__}: {error}"})
    # D(best) has no optimizer, so it is identical for every optimization
    # seed.  One row per seed lets the summary pair it with the method runs.
    return [{**row, "opt_seed": int(opt_seed)} for opt_seed in opt_seeds]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config_official_pool.yaml")
    parser.add_argument("--problems", help="comma-separated canonical problem names")
    parser.add_argument("--training-sizes", help="comma-separated official-pool N values")
    parser.add_argument("--offline-seeds", help="comma-separated subset seeds")
    parser.add_argument("--optimization-seeds", help="comma-separated optimizer seeds to pair with")
    parser.add_argument("--n-gen", type=int, help="generation count of the compared methods")
    parser.add_argument("--pop-size", type=int, help="population size of the compared methods")
    parser.add_argument("--output-size", type=int, help="solutions kept; defaults to --pop-size")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--subset-cache-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    import yaml

    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    ablation = config.get("sample_size_ablation") or {}

    def resolve(value):
        path = Path(value)
        return (path if path.is_absolute() else config_path.parent / path).resolve()

    args.problems = [
        canonical_problem_name(name)
        for name in (_csv(args.problems) or config.get("problem_names") or [])
    ]
    args.training_sizes = _csv(args.training_sizes, int) or list(
        ablation.get("offline_sample_sizes") or []
    )
    args.offline_seeds = _csv(args.offline_seeds, int) or list(ablation.get("offline_seeds") or [])
    args.optimization_seeds = _csv(args.optimization_seeds, int) or list(
        ablation.get("optimization_seeds") or []
    )
    for name in ("n_gen", "pop_size"):
        if getattr(args, name) is None:
            setattr(args, name, int(ablation.get(name, config.get(name, 100))))
    if args.output_size is None:
        args.output_size = args.pop_size
    args.output_dir = (
        args.output_dir.resolve() if args.output_dir
        else REPO_ROOT / "output"
    )
    args.subset_cache_dir = (
        args.subset_cache_dir.resolve() if args.subset_cache_dir
        else resolve(ablation.get("subset_cache_dir", "data_subsets"))
    )

    unknown = sorted(set(args.problems) - set(PROBLEM_SPECS))
    if unknown:
        parser.error(f"unknown problems: {unknown}")
    for label, values in (
        ("problems", args.problems),
        ("training sizes", args.training_sizes),
        ("offline seeds", args.offline_seeds),
        ("optimization seeds", args.optimization_seeds),
    ):
        if not values:
            parser.error(f"no {label} were given on the command line or in {config_path}")
    if any(size < 2 for size in args.training_sizes):
        parser.error("training sizes must be at least 2")
    if min(args.n_gen, args.pop_size, args.output_size) < 1:
        parser.error("--n-gen, --pop-size and --output-size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    plan = list(itertools.product(args.problems, args.training_sizes, args.offline_seeds))
    if args.dry_run:
        print(f"Protocol: {PROTOCOL_VERSION}")
        print(
            f"Plan: {len(plan)} offline subsets, {len(plan) * len(args.optimization_seeds)} "
            f"rows; output_size={args.output_size}"
        )
        print(f"Output: {result_path(args.output_dir)}")
        print(f"Subset cache: {args.subset_cache_dir}")
        for problem, size, offline_seed in plan:
            print(f"{D_BEST_METHOD} | {problem} | N={size} | offline_seed={offline_seed}")
        return 0

    from experiments.result_recording import append_csv_rows
    from src.official_pool import load_official_subset

    path = result_path(args.output_dir)
    completed = read_success_keys(path) if args.resume else set()
    written = skipped = failed = 0
    for problem, size, offline_seed in plan:
        pending = [
            seed for seed in args.optimization_seeds
            if (
                PROTOCOL_VERSION, problem, int(args.n_gen), int(args.pop_size),
                int(size), int(offline_seed), int(seed), int(args.output_size),
            ) not in completed
        ]
        skipped += len(args.optimization_seeds) - len(pending)
        if not pending:
            continue
        try:
            task, data = load_official_subset(
                cache_root=args.subset_cache_dir,
                problem_name=problem,
                sample_size=int(size),
                offline_seed=int(offline_seed),
                all_sample_sizes=tuple(int(value) for value in args.training_sizes),
                return_task=True,
            )
        except Exception as error:
            print(
                f"[D(best)] {problem} | N={size} | offline_seed={offline_seed} "
                f"could not load its offline subset: {type(error).__name__}: {error}",
                file=sys.stderr, flush=True,
            )
            failed += len(pending)
            continue
        rows = build_rows(problem, size, offline_seed, pending, data, args, task.problem)
        append_csv_rows(path, RESULT_FIELDS, rows)
        if rows[0]["status"] == "success":
            written += len(rows)
            reevaluated = rows[0][REEVALUATED_HV]
            print(
                f"[D(best)] {problem} | N={size} | offline_seed={offline_seed} | "
                f"HV={rows[0]['HVreal']:.6f} | re-evaluated="
                + (f"{reevaluated:.6f}" if reevaluated != "" else "not available"),
                flush=True,
            )
            if rows[0]["error_message"]:
                print(f"[D(best)] {problem}: {rows[0]['error_message']}", file=sys.stderr, flush=True)
        else:
            failed += len(rows)
            print(
                f"[D(best)] {problem} | N={size} | offline_seed={offline_seed} "
                f"failed: {rows[0]['error_message']}",
                file=sys.stderr, flush=True,
            )
    print(f"D(best): {written} rows written, {skipped} already current, {failed} failed -> {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
