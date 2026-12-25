#!/usr/bin/env python3
"""Run the rebuttal controls and collect calibration and ranking diagnostics."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import platform
import resource
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.stats import spearmanr

from experiments.method_registry import METHOD_REGISTRY
from experiments.progress import ProgressReporter
from experiments.sample_size_common import (
    _prepare_predictor_group,
    _persist_qr_models_for_fork,
    _run_prepared_predictor_method,
    _survival,
    cleanup_model_storage,
    configure_method_settings,
    current_protocol_version,
    load_config_file,
)
from experiments.worker_runtime import (
    allocated_memory_gib,
    group_log_path,
    initialize_worker_threads,
    redirect_process_output,
    set_worker_thread_environment,
)
from src.offline_moo_adapter import evaluate_offline_moo_objectives_and_feasibility
from src.problem_specs import canonical_problem_name
from src.survival import Survival_standard, _rank_and_crowd
from src.uncertainty import eb_shrinkage_params


PROTOCOL = "rebuttal_controls_v1"
P0_PRIMARY_VARIANTS = ("normal", "dr", "ebu_dr")
PRIMARY = {
    (spec.family, spec.category): spec for spec in METHOD_REGISTRY.values()
    if spec.category in (*P0_PRIMARY_VARIANTS, "ebu_only_sort")
}
FAMILIES = ("gpr_matern", "gpr_rbf", "qr", "bnn")
SHARED_CPU_FAMILIES = ("gpr_matern", "gpr_rbf", "bnn")
COMBINED_DIAGNOSTICS = ("dominance_diagnostics.csv", "oof_diagnostics.csv", "fit_profile.csv")
DEFAULT_COMBINED_OUTPUT = ROOT / "output/rebuttal_primary_methods"
DEFAULT_RESULTS_CSV_DIR = DEFAULT_COMBINED_OUTPUT / "csv"
_SEARCH_STATE = None
_CPU_BUDGET = None
MAX_CPU_SEARCH_WORKERS = 50


def shuffled_view(adjusted, shuffle_seed, offline_seed, opt_seed, generation):
    """Permute whole rows using a stream independent of NSGA-II."""
    rng = np.random.default_rng([shuffle_seed, offline_seed, opt_seed, generation])
    return adjusted[rng.permutation(len(adjusted))]


class RankingControl(Survival_standard):
    """Change the survival ranking view and retain raw crowding and mating."""

    def __init__(self, ranking_view):
        super().__init__()
        self.ranking_view = ranking_view

    def _do(self, problem, pop, *args, algorithm, random_state=None, n_survive=None, **kwargs):
        raw, std = pop.get("F", "std")
        rank_view = self.ranking_view(raw, std, int(algorithm.n_gen))
        return _rank_and_crowd(
            pop, rank_view, raw, n_survive, random_state,
            nds=self.nds, crowding_func=self.crowding_func,
        )


class RecordedSurvival(Survival_standard):
    """Capture search inputs before survival, without computing true objectives."""

    def __init__(self, survival, record):
        super().__init__()
        self.filter_infeasible = survival.filter_infeasible
        self.survival = survival
        # Pymoo deep-copies the algorithm. The function retains its original
        # closure so the caller can read the snapshots after minimize returns.
        self.record = record

    def _do(self, problem, pop, *args, algorithm, **kwargs):
        self.record(int(algorithm.n_gen), pop)
        return self.survival._do(problem, pop, *args, algorithm=algorithm, **kwargs)


class TimedSorting:
    def __init__(self, sorting, record):
        self.sorting = sorting
        self.record = record

    def do(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self.sorting.do(*args, **kwargs)
        finally:
            self.record(time.perf_counter() - started)


def dominance_edges(values):
    """Directed strict Pareto dominance in a minimization problem."""
    left, right = values[:, None, :], values[None, :, :]
    return np.all(left <= right, axis=2) & np.any(left < right, axis=2)


def dominance_diagnostics(raw, views, truth, valid, *, record_timing=False):
    """Compare every ranking view on the same candidates and oracle labels."""
    raw_edges = dominance_edges(raw[valid])
    true_edges = dominance_edges(truth[valid])
    false_raw = raw_edges & ~true_edges
    true_raw = raw_edges & true_edges
    n_valid = int(valid.sum())
    nds = NonDominatedSorting()
    for label, view in views.items():
        started = time.perf_counter()
        fronts = nds.do(view)
        sorting_time = time.perf_counter() - started
        edges = dominance_edges(view[valid])
        removed, added = raw_edges & ~edges, edges & ~raw_edges
        yield {
            "variant": label,
            "candidates": len(raw),
            "oracle_valid_candidates": n_valid,
            "directed_pairs": n_valid * (n_valid - 1),
            "first_front_size": len(fronts[0]),
            "first_front_fraction": len(fronts[0]) / len(raw),
            "number_of_fronts": len(fronts),
            "raw_false_edges": int(false_raw.sum()),
            "raw_true_edges": int(true_raw.sum()),
            "removed_false_edges": int((removed & ~true_edges).sum()),
            "removed_true_edges": int((removed & true_edges).sum()),
            "added_false_edges": int((added & ~true_edges).sum()),
            "added_true_edges": int((added & true_edges).sum()),
            "true_positive": int((edges & true_edges).sum()),
            "false_positive": int((edges & ~true_edges).sum()),
            "false_negative": int((~edges & true_edges).sum()),
            "true_negative": int((~edges & ~true_edges).sum()) - n_valid,
            **({"pool_nds_seconds": sorting_time} if record_timing else {}),
        }


def make_views(ebu, beta, shuffle_seeds, offline_seed, opt_seed):
    def hybrid(raw, std, generation):
        return np.column_stack((raw, ebu.adjusted(raw, std)))

    def penalty(raw, std, generation):
        return raw + beta * std

    def shuffled(raw, std, generation, shuffle_seed):
        adjusted = ebu.adjusted(raw, std)
        shuffled_adjusted = shuffled_view(
            adjusted, shuffle_seed, offline_seed, opt_seed, generation,
        )
        return np.column_stack((raw, shuffled_adjusted))

    return {
        "normal": lambda raw, std, generation: raw,
        "ebu_dr": hybrid,
        "uncertainty_penalty": penalty,
        **{
            f"ebu_shuffled_{seed}": (
                lambda raw, std, generation, seed=seed: shuffled(raw, std, generation, seed)
            )
            for seed in shuffle_seeds
        },
    }


def seed_ranking_views(native, args, offline_seed, opt_seed):
    ebu, _ = native["ebu_dr"]
    views = make_views(ebu, args.beta, args.shuffle_seeds, offline_seed, opt_seed)
    if "ebu_only_sort" in native:
        views["ebu_only_sort"] = lambda raw, std, generation: ebu.adjusted(raw, std)
    return views


def run_seed_searches(prepared, native, stage, group_dir, args, cell, fingerprint, opt_seed, labels):
    family, problem, size, offline_seed = cell
    views = seed_ranking_views(native, args, offline_seed, opt_seed)
    pools = {}
    rows = []
    normal_spec = PRIMARY[family, "normal"]
    pool_sources = (
        {"ebu_only_sort", f"ebu_shuffled_{args.shuffle_seeds[0]}"}
        if args.new_only else {"normal", "ebu_dr"}
    )
    for label in labels:
        if label in native:
            survival, setup_time = native[label]
        else:
            survival = RankingControl(views[label])
            setup_time = 0.0 if label == "uncertainty_penalty" else native["ebu_dr"][1]
        spec = PRIMARY.get((family, label))
        if spec is None:
            spec = replace(normal_spec, name=f"{normal_spec.name} + {label}")
        timing = {}
        evaluation_timing = None
        if args.include_ebu_only_sort:
            timing = {"search_surrogate_eval_seconds": 0.0, "search_nds_seconds": 0.0}

            def evaluation_timing(seconds):
                timing["search_surrogate_eval_seconds"] += seconds

            def sorting_timing(seconds):
                timing["search_nds_seconds"] += seconds

            survival = copy(survival)
            survival.nds = TimedSorting(survival.nds, sorting_timing)
        if label in pool_sources:
            def record(generation, pop, source=label):
                if generation in args.diagnostic_generations:
                    pools[source, generation] = tuple(
                        np.asarray(value, dtype=float).copy()
                        for value in pop.get("X", "F", "std")
                    )

            survival = RecordedSurvival(survival, record)
        result, _ = _run_prepared_predictor_method(
            prepared, stage, problem, size, offline_seed, spec, [opt_seed],
            args.n_gen, args.pop_size, dataset_source="official_pool",
            survival_bundle=(survival, setup_time),
            evaluation_timing=evaluation_timing,
        )
        row = result[0]
        if row["status"] != "success":
            raise RuntimeError(f"{cell}, opt {opt_seed}, {label}: {row['error_message']}")
        version_source = (
            PRIMARY[family, "ebu_dr"] if label.startswith("ebu_shuffled_")
            else PRIMARY.get((family, label), normal_spec)
        )
        base_version = current_protocol_version("official_pool", version_source.name, problem)
        version = f"{base_version}+{PROTOCOL}+{fingerprint}"
        row["run_id"] = row["run_id"].replace(row["protocol_version"], version, 1)
        row.update(
            family=family, variant=label, protocol_version=version,
            beta=args.beta if label == "uncertainty_penalty" else "",
            shuffle_seed=label.rsplit("_", 1)[1] if label.startswith("ebu_shuffled_") else "",
            candidate_file=str(group_dir / row["candidate_file"]),
        )
        row.update(timing)
        rows.append(row)
    return rows, pools


def finish_paired_seed(prepared, native, args, cell, opt_seed, rows, pools):
    family, problem, size, offline_seed = cell
    if not args.new_only:
        target = next(row for row in rows if row["variant"] == "ebu_dr")
        for row in rows:
            row["ebu_dr_hv_advantage"] = target["HVreal"] - row["HVreal"]
            row["ebu_dr_igdplus_advantage"] = row["IGDplus"] - target["IGDplus"]

    diagnostics = []
    run_identity = rows[0]
    views = seed_ranking_views(native, args, offline_seed, opt_seed)
    # All searches for this seed have finished before querying the diagnostic oracle.
    for (source, generation), (decisions, raw, std) in sorted(pools.items()):
        truth, feasible = evaluate_offline_moo_objectives_and_feasibility(
            prepared["problem"], decisions,
        )
        valid = np.isfinite(truth).all(axis=1)
        if feasible is not None:
            valid &= feasible
        rank_views = {label: view(raw, std, generation) for label, view in views.items()}
        if args.include_ebu_only_sort:
            rank_views["duplicate_surrogate"] = np.column_stack((raw, raw))
        for record in dominance_diagnostics(
            raw, rank_views, truth, valid, record_timing=args.new_only,
        ):
            diagnostics.append(dict(
                record, family=family, problem=problem, training_size=size,
                offline_seed=offline_seed, opt_seed=opt_seed, pool_source=source,
                generation=generation, surrogate_fit_id=run_identity["surrogate_fit_id"],
                subset_indices_hash=run_identity["subset_indices_hash"],
            ))
    return rows, diagnostics


def run_paired_seed(prepared, native, stage, group_dir, args, cell, opt_seed, fingerprint):
    rows, pools = run_seed_searches(
        prepared, native, stage, group_dir, args, cell, fingerprint, opt_seed, args.variant_result_files,
    )
    return finish_paired_seed(prepared, native, args, cell, opt_seed, rows, pools)


def initialize_search_worker(state):
    global _SEARCH_STATE
    _SEARCH_STATE = state
    initialize_worker_threads(1)


def run_search_task(task):
    from threadpoolctl import threadpool_limits

    opt_seed, variant = task
    with threadpool_limits(limits=1):
        rows, pools = run_seed_searches(*_SEARCH_STATE, opt_seed, (variant,))
    return opt_seed, rows[0], pools


def run_parallel_searches(prepared, native, stage, group_dir, args, cell, fingerprint, workers):
    """Fork after fitting so optimizer processes inherit the same fitted predictors."""
    family = cell[0]
    if family == "qr":
        _persist_qr_models_for_fork(prepared["pair"])
    tasks = list(itertools.product(args.opt_seeds, args.variant_result_files))
    batches = {seed: ([], {}) for seed in args.opt_seeds}
    print(f"[{family}-phase] starting parallel optimization | tasks={len(tasks)} | workers={workers}", flush=True)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("fork"),
        initializer=initialize_search_worker,
        initargs=((prepared, native, stage, group_dir, args, cell, fingerprint),),
    ) as pool:
        for seed, row, pools in pool.map(run_search_task, tasks):
            seed_rows, seed_pools = batches[seed]
            seed_rows.append(row)
            seed_pools.update(pools)

    rows, diagnostics = [], []
    for seed, (seed_rows, seed_pools) in batches.items():
        _, seed_diagnostics = finish_paired_seed(prepared, native, args, cell, seed, seed_rows, seed_pools)
        rows.extend(seed_rows)
        diagnostics.extend(seed_diagnostics)
    return rows, diagnostics


@contextmanager
def reserve_cpus(requested, *, minimum=1):
    """Share one CPU budget between concurrent fits and optimizer pools."""
    if _CPU_BUDGET is None:
        yield requested
        return
    available, changed = _CPU_BUDGET
    with changed:
        changed.wait_for(lambda: available.value >= minimum)
        assigned = min(requested, available.value)
        available.value -= assigned
    try:
        yield assigned
    finally:
        with changed:
            available.value += assigned
            changed.notify_all()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_variant_results(directory, rows, result_files):
    """Write one search table per variant, including when upgrading a checkpoint."""
    grouped = {variant: [] for variant in result_files}
    for row in rows:
        grouped[row["variant"]].append(row)
    for variant, name in result_files.items():
        temporary = directory / f".{name}.tmp"
        write_csv(temporary, grouped[variant])
        temporary.replace(directory / name)


def complete_variant_results(directory, args, cell, fingerprint):
    """Check the named tables for one successful row per variant and seed."""
    expected_seeds = {str(seed) for seed in args.opt_seeds}
    expected_cell = tuple(map(str, cell))
    cell_fields = ("family", "problem", "training_size", "offline_seed")
    protocol_suffix = f"+{PROTOCOL}+{fingerprint}"
    fit_ids = set()
    try:
        for variant, name in args.variant_result_files.items():
            with (directory / name).open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source, strict=True))
            recorded_seeds = {row.get("opt_seed") for row in rows}
            if len(rows) != len(expected_seeds) or recorded_seeds != expected_seeds:
                return False
            for row in rows:
                if (
                    None in row or None in row.values()
                    or row.get("variant") != variant
                    or row.get("status") != "success"
                    or tuple(row.get(field) for field in cell_fields) != expected_cell
                    or not row.get("protocol_version", "").endswith(protocol_suffix)
                    or not row.get("surrogate_fit_id")
                ):
                    return False
                fit_ids.add(row["surrogate_fit_id"])
    except (FileNotFoundError, UnicodeError, csv.Error):
        return False
    return len(fit_ids) == 1


def reusable_combined_cell(directory, args, cell, fingerprint):
    if not all((directory / name).is_file() for name in COMBINED_DIAGNOSTICS):
        return False
    if complete_variant_results(directory, args, cell, fingerprint):
        return True
    legacy = directory / "results.csv"
    if not legacy.is_file():
        return False
    with TemporaryDirectory(prefix=".split-results-", dir=directory) as temporary:
        staged = Path(temporary)
        try:
            with legacy.open(newline="", encoding="utf-8") as source:
                write_variant_results(staged, csv.DictReader(source, strict=True), args.variant_result_files)
        except (FileNotFoundError, UnicodeError, csv.Error, KeyError):
            return False
        if not complete_variant_results(staged, args, cell, fingerprint):
            return False
        for name in args.variant_result_files.values():
            (staged / name).replace(directory / name)
    return True


def merge_csv_files(destination, paths, extra_fields=None):
    """Merge CSVs without holding the full benchmark in memory."""
    fields = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            fields.update(dict.fromkeys(csv.DictReader(handle).fieldnames or ()))
    fields.update(dict.fromkeys(extra_fields or ()))
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            for index, path in enumerate(paths):
                with path.open(newline="", encoding="utf-8") as source:
                    rows = csv.DictReader(source)
                    if extra_fields and index == len(paths) - 1:
                        rows = (dict(row, **extra_fields) for row in rows)
                    writer.writerows(rows)
    temporary.replace(destination)


def append_group_csv(source_path, target_path, extra_fields=None):
    """Append one group in the coordinator, allowing older tables to add columns."""
    with source_path.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        group_fields = list(dict.fromkeys([*(rows.fieldnames or ()), *(extra_fields or ())]))
        with target_path.open("a+", newline="", encoding="utf-8") as target:
            target.seek(0)
            header = next(csv.reader(target), [])
            if not header or set(group_fields).issubset(header):
                target.seek(0, os.SEEK_END)
                writer = csv.DictWriter(target, fieldnames=header or group_fields)
                if not header:
                    writer.writeheader()
                if extra_fields:
                    rows = (dict(row, **extra_fields) for row in rows)
                writer.writerows(rows)
                return
    merge_csv_files(target_path, (target_path, source_path), extra_fields)


def result_cell(row):
    try:
        return row["family"], row["problem"], int(row["training_size"]), int(row["offline_seed"])
    except (KeyError, TypeError, ValueError):
        return None


def csv_rows(path):
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as source:
            yield from csv.DictReader(source)


def method_result_path(csv_dir, family, variant):
    return csv_dir / f"results_{family}_{variant}.csv"


@contextmanager
def lock_method_csvs(directory, families):
    """Serialize short reads and writes of the method CSVs."""
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for family in sorted(families):
            lock = stack.enter_context((directory / f".{family}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def lock_run_problems(stack, directory, cells):
    """Avoid fitting the same family's problem in two active jobs."""
    locks = directory / ".problem_locks"
    locks.mkdir(parents=True, exist_ok=True)
    for family, problem in sorted({cell[:2] for cell in cells}):
        lock = stack.enter_context((locks / f"{family}_{problem}.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"{family} / {problem} is already running against {directory}") from error


def result_settings_id(plan):
    # A problem or seed selection changes the run manifest, but not how a row is computed.
    fields = ("config", "subset_cache_dir", "n_gen", "pop_size", "beta", "shuffle_seeds", "search_variants")
    values = {field: plan[field] for field in fields}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]


def row_fingerprint(row):
    _, separator, fingerprint = (row.get("protocol_version") or "").rpartition(f"+{PROTOCOL}+")
    return fingerprint if separator else None


def recorded_fits(output):
    if not all((output / name).is_file() for name in COMBINED_DIAGNOSTICS):
        return set()
    return {
        row["surrogate_fit_id"] for row in csv_rows(output / "fit_profile.csv")
        if row.get("surrogate_fit_id") and None not in row and None not in row.values()
    }


def search_row_key(row):
    return result_cell(row), row.get("variant"), row.get("opt_seed"), row.get("surrogate_fit_id")


def migrate_legacy_search_csvs(output, args, fingerprint, metadata, fits, missing):
    """Import earlier per-job CSV rows without duplicating shared results."""
    changed = False
    if not fits or not missing:
        return changed
    for family in args.families:
        for variant, name in args.variant_result_files.items():
            destination = method_result_path(args.results_csv_dir, family, variant)
            sources = (method_result_path(output / "csv", family, variant), output / name)
            source = next((path for path in sources if path != destination and path.is_file()), None)
            if source is None:
                continue
            existing = {search_row_key(row) for row in csv_rows(destination)}
            imported = []
            for row in csv_rows(source):
                key = search_row_key(row)
                if (
                    key[0] in missing and row.get("family") == family and row.get("variant") == variant
                    and row.get("status") == "success" and row_fingerprint(row) == fingerprint
                    and row.get("surrogate_fit_id") in fits
                    and None not in row and None not in row.values() and key not in existing
                ):
                    imported.append(row)
                    existing.add(key)
            if imported:
                with TemporaryDirectory(prefix=".import-results-", dir=output) as directory:
                    staged = Path(directory) / name
                    write_csv(staged, imported)
                    append_group_csv(staged, destination, metadata)
                changed = True
    return changed


def legacy_result_origins(output, args, fingerprint, settings_id):
    """Resolve result rows written before the shared tables recorded their source."""
    origins = {(family, fingerprint): (settings_id, output) for family in args.families}
    for family in args.families:
        owner_path = args.results_csv_dir / f".{family}.run.json"
        if not owner_path.is_file():
            continue
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
        owner_fingerprint = owner["fingerprint"]
        directory = Path(owner["output_dir"])
        manifest = directory / "manifest.json"
        if manifest.is_file():
            origins[family, owner_fingerprint] = (
                result_settings_id(json.loads(manifest.read_text(encoding="utf-8"))), directory,
            )
    return origins


def filter_csv(path, keep):
    """Atomically filter an existing CSV while preserving its columns."""
    temporary = path.with_name(f".{path.name}.recovery")
    with path.open(newline="", encoding="utf-8") as source, temporary.open(
        "w", newline="", encoding="utf-8"
    ) as target:
        rows = csv.DictReader(source)
        if rows.fieldnames:
            writer = csv.DictWriter(target, fieldnames=rows.fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in rows if keep(row))
    temporary.replace(path)


def completed_csv_cells(output, args, cells, fingerprint, settings_id, local_fits):
    """Check only this job's keys in shared CSVs, preserving all other rows."""
    planned = set(cells)
    seeds = {str(seed) for seed in args.opt_seeds}
    expected = {(variant, seed) for variant in args.variant_result_files for seed in seeds}
    origins = legacy_result_origins(output, args, fingerprint, settings_id)
    known_fits = {output: local_fits}

    def relevant(row, family):
        cell = result_cell(row)
        if cell not in planned or cell[0] != family or row.get("opt_seed") not in seeds:
            return False
        saved_settings = row.get("result_settings_id")
        if not saved_settings:
            saved_settings = origins.get((family, row_fingerprint(row)), (None, None))[0]
        return saved_settings == settings_id

    seen, touched = {}, set()
    search_paths = [
        (family, variant, method_result_path(args.results_csv_dir, family, variant))
        for family in args.families for variant in args.variant_result_files
    ]
    for family, variant, path in search_paths:
        for row in csv_rows(path):
            if not relevant(row, family):
                continue
            cell, fit = result_cell(row), row.get("surrogate_fit_id")
            touched.add(cell)
            if (
                not fit or row.get("status") != "success" or row.get("variant") != variant
                or None in row or None in row.values()
            ):
                continue
            if not row.get("result_settings_id"):
                _, origin = origins[family, row_fingerprint(row)]
                if origin not in known_fits:
                    known_fits[origin] = recorded_fits(origin)
                if fit not in known_fits[origin]:
                    continue
            seen.setdefault(cell, {}).setdefault(fit, set()).add((variant, row["opt_seed"]))

    completed = {cell for cell, fits in seen.items() if any(keys == expected for keys in fits.values())}
    incomplete = touched - completed
    if incomplete:
        for family, _, path in search_paths:
            if path.is_file():
                filter_csv(path, lambda row: not (result_cell(row) in incomplete and relevant(row, family)))
    return completed


def summarize_oof(archive, rules, identity):
    """Use the saved predictions to recompute pooled and fold-level moments."""
    with np.load(archive, allow_pickle=False) as saved:
        predictions, std, y, folds = (
            saved[name] for name in ("oof_mean", "oof_std", "y", "fold_ids")
        )
    masks = [("pooled", "", np.ones(len(y), dtype=bool))]
    for fold in np.unique(folds):
        masks.extend([
            ("within_fold", int(fold), folds == fold),
            ("leave_one_fold_out", int(fold), folds != fold),
        ])
    for scope, fold, mask in masks:
        if mask.sum() <= len(np.unique(folds[mask])):
            continue
        moments = []
        _, tau2, c, slope, _, signal = eb_shrinkage_params(
            predictions[mask], std[mask], y[mask], folds[mask],
            diagnostics=moments, **rules,
        )
        for objective, stats in enumerate(moments):
            residual = y[mask, objective] - predictions[mask, objective]
            uncertainty = std[mask, objective]
            rho = None
            if np.ptp(uncertainty) > 0 and np.ptp(np.abs(residual)) > 0:
                rho = float(spearmanr(uncertainty, np.abs(residual)).statistic)
            yield {
                **identity,
                "scope": scope, "fold": fold, "rows": int(mask.sum()), "objective": objective,
                "c": float(c[objective]), "tau2": float(tau2[objective]),
                "signal": bool(signal[objective]), "fallback": not bool(signal[objective]),
                "slope": float(slope[objective]),
                "residual_bias": float(residual.mean()),
                "residual_rmse": float(np.sqrt(np.mean(residual**2))),
                "uncertainty_abs_error_spearman": rho,
                **stats,
            }


def peak_rss_mib(who):
    """Return the OS-reported cumulative high-water RSS for this process class."""
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(who).ru_maxrss / divisor


def group_path(cell):
    family, problem, size, offline_seed = cell
    return Path("groups") / family / problem / f"N{size}_offline{offline_seed}"


def pending_path(output, cell):
    family, problem, size, offline_seed = cell
    return output / ".pending" / f"{family}__{problem}__N{size}_offline{offline_seed}"


def publish_combined_cell(output, args, cell, path, metadata, local_fits, *, recovering=False):
    pending = path == pending_path(output, cell)
    if pending:
        for candidate in (path / "candidates").rglob("*.npz"):
            destination = output / candidate.relative_to(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(destination)
    fit = next(csv_rows(path / "fit_profile.csv"))["surrogate_fit_id"]
    if fit not in local_fits:
        for name in COMBINED_DIAGNOSTICS:
            target = output / name
            if recovering and target.is_file():
                filter_csv(target, lambda row: row.get("surrogate_fit_id") != fit)
            append_group_csv(path / name, target)
        local_fits.add(fit)
    # Shared search rows are published after this group's artifacts and diagnostics.
    family = cell[0]
    with lock_method_csvs(args.results_csv_dir, (family,)):
        for variant, name in args.variant_result_files.items():
            append_group_csv(path / name, method_result_path(args.results_csv_dir, family, variant), metadata)
    if pending:
        shutil.rmtree(path)


def saved_cell(output, args, cell, fingerprint):
    destination = output / group_path(cell)
    if destination.is_dir() and (
        not args.new_only or reusable_combined_cell(destination, args, cell, fingerprint)
    ):
        return destination
    return None


def run_cell(output, args, cell, fingerprint):
    family, problem, size, offline_seed = cell
    relative = group_path(cell)
    destination = pending_path(output, cell) if args.new_only else output / relative
    candidate_prefix = Path() if args.new_only else relative
    if destination.exists():
        print(f"Re-running incomplete {relative}", flush=True)
    else:
        print(f"Running {relative}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".running-", dir=destination.parent) as directory, ExitStack() as fitting:
        stage = Path(directory)
        if family in SHARED_CPU_FAMILIES:
            fitting.enter_context(reserve_cpus(1))
        prepared = _prepare_predictor_group(
            stage, problem, size, offline_seed, PRIMARY[family, "normal"],
            dataset_source="official_pool", subset_cache_root=args.subset_cache_dir,
            all_sample_sizes=args.train_sizes,
        )
        try:
            native = {
                label: _survival(
                    PRIMARY[family, label], prepared["pair"], prepared["data"],
                    output_dir=output, problem_name=problem, training_size=size,
                    offline_seed=offline_seed,
                    record_oof=args.include_ebu_only_sort and label == "ebu_dr",
                )
                for label in dict.fromkeys(("ebu_dr", *args.primary_variants))
            }
            fitting.close()
            if family in SHARED_CPU_FAMILIES:
                cpu_models = family != "bnn" or all(
                    str(model.device) == "cpu" for model in prepared["pair"]
                )
                requested = cpu_search_worker_limit(args) if cpu_models else 1
                optimization_budget = reserve_cpus(requested, minimum=min(2, requested))
            else:
                optimization_budget = nullcontext(getattr(args, "qr_optimization_workers", 1) if family == "qr" else 1)
            with optimization_budget as search_workers:
                if search_workers > 1:
                    rows, diagnostics = run_parallel_searches(
                        prepared, native, stage, candidate_prefix, args, cell, fingerprint, search_workers,
                    )
                else:
                    rows, diagnostics = [], []
                    for opt_seed in args.opt_seeds:
                        print(f"  Optimization seed {opt_seed}", flush=True)
                        seed_rows, seed_diagnostics = run_paired_seed(
                            prepared, native, stage, candidate_prefix, args, cell, opt_seed, fingerprint,
                        )
                        rows.extend(seed_rows)
                        diagnostics.extend(seed_diagnostics)
            if args.new_only:
                write_variant_results(stage, rows, args.variant_result_files)
            else:
                write_csv(stage / "results.csv", rows)
            write_csv(stage / "dominance_diagnostics.csv", diagnostics)
            if args.include_ebu_only_sort:
                ebu = native["ebu_dr"][0]
                identity = {
                    "family": family, "problem": problem, "training_size": size,
                    "offline_seed": offline_seed, "surrogate_fit_id": prepared["surrogate_fit_id"],
                    "subset_indices_hash": rows[0]["subset_indices_hash"],
                    "oof_archive": str(ebu.oof_archive.relative_to(output)),
                }
                write_csv(stage / "oof_diagnostics.csv", list(
                    summarize_oof(ebu.oof_archive, args.ebu_rules, identity)
                ))
                model_selection = prepared["bnn_model_selection_seconds"]
                device = str(getattr(prepared["pair"][0], "device", "cpu"))
                cuda_peak_reserved = None
                if device.startswith("cuda"):
                    import torch

                    cuda_peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**2
                write_csv(stage / "fit_profile.csv", [{
                    **identity,
                    "n_var": int(prepared["problem"].n_var),
                    "n_obj": int(prepared["problem"].n_obj),
                    "bnn_model_selection_seconds": model_selection,
                    "final_fit_seconds": prepared["training_time"] - model_selection,
                    "cold_ebu_calibration_seconds": ebu.calibration_seconds,
                    "process_peak_rss_mib": peak_rss_mib(resource.RUSAGE_SELF),
                    "child_peak_rss_mib": peak_rss_mib(resource.RUSAGE_CHILDREN),
                    "surrogate_device": device,
                    "torch_cuda_peak_reserved_mib": cuda_peak_reserved,
                    "node": platform.node(), "platform": platform.platform(),
                    "allocated_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
                    "worker_pid": os.getpid(),
                    "search_workers": search_workers,
                }])
        finally:
            cleanup_model_storage(prepared["pair"])
        if destination.exists():
            with TemporaryDirectory(prefix=".replaced-", dir=destination.parent) as directory:
                previous = Path(directory) / destination.name
                destination.rename(previous)
                try:
                    stage.rename(destination)
                except BaseException:
                    previous.rename(destination)
                    raise
        else:
            stage.rename(destination)
    return destination


def qr_search_worker_limit(args, groups):
    if "fork" not in mp.get_all_start_methods():
        return 1
    return min(
        MAX_CPU_SEARCH_WORKERS,
        max(1, args.max_workers // groups),
        len(args.opt_seeds) * len(args.variant_result_files),
    )


def qr_fit_settings(args, config, groups):
    settings = config.get("sample_size_ablation", {})
    cpus_per_group = args.max_workers // groups
    max_fit_cpus = int(settings.get("qr_max_fit_cpus", 8))
    fit_cpus = int(settings.get("qr_fit_cpus", max_fit_cpus))
    oof_workers = int(settings.get("qr_oof_workers", 1))
    if min(max_fit_cpus, fit_cpus, oof_workers) < 1:
        raise ValueError("QR fit CPUs and OOF workers must be positive.")
    oof_workers = min(oof_workers, cpus_per_group)
    return {
        "qr_fit_cpus": min(max_fit_cpus, fit_cpus, cpus_per_group // oof_workers),
        "qr_oof_workers": oof_workers,
    }


def cpu_search_worker_limit(args):
    if "fork" not in mp.get_all_start_methods():
        return 1
    return min(
        MAX_CPU_SEARCH_WORKERS, args.max_workers,
        len(args.opt_seeds) * len(args.variant_result_files),
    )


def worker_limits(args, config):
    limit = args.max_workers
    limits = dict.fromkeys(args.families, limit)
    if limit > 1 and "qr" in limits:
        settings = config.get("sample_size_ablation", {})
        memory = allocated_memory_gib(limit)
        reserve = float(settings.get("qr_memory_reserve_gb", 32.0))
        per_group = float(settings.get("qr_memory_gb_per_group", 160.0))
        if per_group <= 0 or reserve < 0:
            raise ValueError("invalid QR automatic memory-planning configuration")
        memory_slots = max(1, int(max(0.0, (memory or 0.0) - reserve) // per_group))
        cpus_per_group = int(settings.get("qr_fit_cpus", 1)) * int(settings.get("qr_oof_workers", 1))
        limits["qr"] = min(
            limit, max(1, int(settings.get("qr_max_group_cap", 2))), memory_slots,
            max(1, limit // max(1, cpus_per_group)),
        )
    if limit > 1 and "bnn" in limits:
        try:
            import torch
        except ImportError:
            pass
        else:
            # All BNN fits select the default CUDA device. Keep one group on it.
            if torch.cuda.is_available():
                limits["bnn"] = 1
    return limits


def initialize_cell_worker(config, cpu_budget=None):
    global _CPU_BUDGET
    _CPU_BUDGET = cpu_budget
    initialize_worker_threads(1)
    configure_method_settings(config)


def run_logged_cell(output, args, cell, fingerprint):
    family, problem, size, offline_seed = cell
    log = group_log_path(output, problem, size, offline_seed, f"rebuttal_{family}")
    with redirect_process_output(log):
        return run_cell(output, args, cell, fingerprint)


def parallel_cells(output, args, config, cells, fingerprint, workers, one_group_per_worker):
    """Yield completed futures with at most one queued group per worker."""
    context = mp.get_context("spawn")
    cpu_budget = None
    if cells[0][0] in SHARED_CPU_FAMILIES and cpu_search_worker_limit(args) > 1:
        cpu_budget = (context.Value("i", args.max_workers, lock=False), context.Condition())
    executor = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=initialize_cell_worker,
        initargs=(config, cpu_budget),
        max_tasks_per_child=1 if one_group_per_worker else None,
    )
    pending = iter(cells)
    active = {}
    try:
        while True:
            for cell in itertools.islice(pending, workers - len(active)):
                active[executor.submit(run_logged_cell, output, args, cell, fingerprint)] = cell
            if not active:
                return
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                yield active.pop(future), future
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def run_cells(output, args, config, cells, fingerprint, limits):
    completed, failures = {}, {}
    pending = []
    central = set()
    if args.new_only:
        local_fits = recorded_fits(output)
        metadata = {"result_settings_id": args.result_settings_id, "run_output_dir": str(output)}
        with lock_method_csvs(args.results_csv_dir, args.families):
            central = completed_csv_cells(output, args, cells, fingerprint, args.result_settings_id, local_fits)
            if migrate_legacy_search_csvs(output, args, fingerprint, metadata, local_fits, set(cells) - central):
                central = completed_csv_cells(output, args, cells, fingerprint, args.result_settings_id, local_fits)

    def finished(cell, path, *, recovering=False):
        if args.new_only:
            publish_combined_cell(output, args, cell, path, metadata, local_fits, recovering=recovering)
        completed[cell] = path

    def recover(cell):
        if args.new_only:
            journal = pending_path(output, cell)
            if journal.is_dir() and reusable_combined_cell(journal, args, cell, fingerprint):
                return journal
        return saved_cell(output, args, cell, fingerprint)

    for cell in cells:
        if cell in central:
            journal = pending_path(output, cell)
            if journal.is_dir():
                shutil.rmtree(journal)
            completed[cell] = output
        else:
            path = recover(cell)
            if path is None:
                pending.append(cell)
                continue
            finished(cell, path, recovering=True)

    searches_per_cell = len(args.variant_result_files) * len(args.opt_seeds)
    progress = ProgressReporter(len(cells) * searches_per_cell, len(completed) * searches_per_cell)
    progress.start()

    def progress_label(cell):
        family, problem, size, seed = cell
        normal = PRIMARY[family, "normal"].name
        names = [
            PRIMARY[family, variant].name if (family, variant) in PRIMARY else f"{normal} + {variant}"
            for variant in args.variant_result_files
        ]
        return f"{problem} | N={size} | offline_seed={seed} | {' -> '.join(names)}"

    def succeeded(cell, path, *, recovering=False):
        finished(cell, path, recovering=recovering)
        progress.record(searches_per_cell, 0, progress_label(cell))

    def failed(cell, error, *, report=True):
        family, problem, size, seed = cell
        failures[cell] = {
            "family": family, "problem": problem, "training_size": size,
            "offline_seed": seed, "error": f"{type(error).__name__}: {error}",
        }
        if report:
            print(f"Failed {cell}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            progress.record(0, searches_per_cell, progress_label(cell))

    for family, stage in itertools.groupby(pending, key=lambda cell: cell[0]):
        stage_cells = list(stage)
        workers = min(limits[family], len(stage_cells))
        stage_args = args
        stage_config = config
        if family == "qr":
            stage_args = copy(args)
            stage_args.qr_optimization_workers = qr_search_worker_limit(args, workers)
            # Apply CPU limits to workers without changing the saved experiment settings.
            stage_config = {
                **config,
                "sample_size_ablation": {
                    **config.get("sample_size_ablation", {}),
                    **qr_fit_settings(args, config, workers),
                },
            }
        if workers == 1 and not (family == "qr" and args.max_workers > 1):
            if family == "qr":
                configure_method_settings(stage_config)
            for cell in stage_cells:
                try:
                    path = run_logged_cell(output, stage_args, cell, fingerprint)
                except Exception as error:
                    if not args.new_only:
                        raise
                    failed(cell, error)
                else:
                    succeeded(cell, path)
            continue

        parallel = parallel_cells(output, stage_args, stage_config, stage_cells, fingerprint, workers, family == "qr")
        try:
            with closing(parallel) as results:
                for cell, future in results:
                    try:
                        path = future.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as error:
                        if not args.new_only:
                            raise
                        failed(cell, error)
                    else:
                        succeeded(cell, path)
        except BrokenProcessPool as error:
            if not args.new_only:
                raise
            print(f"[worker-pool-failed] {family}: {error}", file=sys.stderr, flush=True)
            # Some workers may have committed a group before the pool exited.
            for cell in stage_cells:
                if cell in completed or cell in failures:
                    continue
                path = recover(cell)
                if path is None:
                    failed(cell, error, report=False)
                else:
                    succeeded(cell, path, recovering=True)
    return [completed[cell] for cell in cells if cell in completed], [
        failures[cell] for cell in cells if cell in failures
    ], progress


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/config_official_pool.yaml")
    parser.add_argument("--problems", help="comma-separated official benchmark problems")
    parser.add_argument("--families", help=f"comma-separated: {', '.join(FAMILIES)}")
    parser.add_argument("--train-sizes")
    parser.add_argument("--offline-seeds")
    parser.add_argument("--opt-seeds")
    parser.add_argument("--shuffle-seeds", default="1,2,3")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument(
        "--include-ebu-only-sort", action="store_true",
        help="include EBU-only-ori-sorting in each shared-surrogate group",
    )
    parser.add_argument(
        "--new-only", action="store_true",
        help="run only the new controls on the full primary configuration by default",
    )
    parser.add_argument("--n-gen", type=int)
    parser.add_argument("--pop-size", type=int)
    parser.add_argument(
        "--max-workers", type=int, default=1,
        help="CPU worker budget for fitting groups and parallel searches",
    )
    parser.add_argument("--subset-cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="directory for this run's diagnostics and candidates")
    parser.add_argument(
        "--results-csv-dir", type=Path, default=DEFAULT_RESULTS_CSV_DIR,
        help="shared directory for combined method CSVs (default: output/rebuttal_primary_methods/csv)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.config = args.config.resolve()
    args.results_csv_dir = args.results_csv_dir.resolve()
    args.explicit_output_dir = args.output_dir is not None
    config = load_config_file(args.config)
    settings = config.get("sample_size_ablation", {})
    if args.problems is None and not args.new_only:
        parser.error("--problems is required for the legacy P0 comparison")
    args.include_ebu_only_sort = args.include_ebu_only_sort or args.new_only
    problems = args.problems.split(",") if args.problems is not None else config.get("problem_names", ())
    args.problems = tuple(canonical_problem_name(name) for name in problems)
    allowed = set(config.get("problem_names", ()))
    if not args.problems or not set(args.problems) <= allowed or len(set(args.problems)) != len(args.problems):
        parser.error("--problems must select distinct benchmark problems in the configuration")
    if args.families is None:
        args.families = ",".join(FAMILIES) if args.new_only else "gpr_matern"
    args.families = tuple(name.strip() for name in args.families.split(","))
    if not set(args.families) <= set(FAMILIES) or len(set(args.families)) != len(args.families):
        parser.error("--families must select distinct supported surrogate families")
    if args.output_dir is None:
        label = args.families[0] if len(args.families) == 1 else "all"
        args.output_dir = (
            args.results_csv_dir.parent / "runs" / label if args.new_only
            else ROOT / "output/rebuttal_controls"
        )
    for field, default, minimum in (
        ("train_sizes", settings.get("offline_sample_sizes", (50, 100, 200, 400, 1000))
         if args.new_only else (50, 1000), 1),
        ("offline_seeds", settings.get("offline_seeds", range(1, 11)), 0),
        ("opt_seeds", settings.get("optimization_seeds", range(1, 11)), 0),
        ("shuffle_seeds", (), 0),
    ):
        raw = getattr(args, field)
        try:
            values = tuple(int(value) for value in (raw.split(",") if raw is not None else default))
        except ValueError:
            parser.error(f"--{field.replace('_', '-')} must contain comma-separated integers")
        if not values or min(values) < minimum or len(set(values)) != len(values):
            parser.error(f"--{field.replace('_', '-')} must contain distinct integers >= {minimum}")
        setattr(args, field, values)
    if not np.isfinite(args.beta) or args.beta <= 0:
        parser.error("--beta must be finite and positive")
    if args.n_gen is None:
        args.n_gen = int(settings.get("n_gen", config.get("n_gen", 100)))
    if args.pop_size is None:
        args.pop_size = int(settings.get("pop_size", config.get("pop_size", 100)))
    if args.n_gen < 1 or args.pop_size < 2:
        parser.error("--n-gen must be positive and --pop-size must be at least 2")
    if args.max_workers < 1:
        parser.error("--max-workers must be positive")
    args.diagnostic_generations = sorted({1, (args.n_gen + 1) // 2, args.n_gen})
    args.primary_variants = (() if args.new_only else P0_PRIMARY_VARIANTS) + (
        ("ebu_only_sort",) if args.include_ebu_only_sort else ()
    )
    search_variants = (
        *args.primary_variants, "uncertainty_penalty",
        *(f"ebu_shuffled_{seed}" for seed in args.shuffle_seeds),
    )
    args.variant_result_files = {variant: f"results_{variant}.csv" for variant in search_variants}
    ebu_config = config.get("ebu_dr", {})
    args.ebu_rules = {
        "tau2_rule": ebu_config.get("tau2_rule", "floor"),
        "c_rule": ebu_config.get("c_rule", "dispersion"),
    }
    args.subset_cache_dir = (
        args.subset_cache_dir or args.config.parent / settings.get("subset_cache_dir", "data_subsets")
    ).resolve()
    args.result_settings_id = result_settings_id({
        "config": config, "subset_cache_dir": str(args.subset_cache_dir),
        "n_gen": args.n_gen, "pop_size": args.pop_size, "beta": args.beta,
        "shuffle_seeds": args.shuffle_seeds, "search_variants": list(args.variant_result_files),
    })
    return args, config


def main(argv=None):
    args, config = parse_args(argv)
    if args.max_workers > 1:
        set_worker_thread_environment(1)
    configure_method_settings(config)
    limits = worker_limits(args, config)
    cells = list(itertools.product(args.families, args.problems, args.train_sizes, args.offline_seeds))
    manifest = {
        "protocol": PROTOCOL, "dataset_source": "official_pool", "config": config,
        **{
            name: getattr(args, name) for name in (
                "families", "problems", "train_sizes", "offline_seeds", "opt_seeds",
                "beta", "shuffle_seeds", "n_gen", "pop_size", "diagnostic_generations",
            )
        },
        "subset_cache_dir": str(args.subset_cache_dir),
        "primary_protocols": sorted({
            current_protocol_version("official_pool", PRIMARY[family, label].name, problem)
            for family in args.families for problem in args.problems
            for label in args.primary_variants
        }),
    }
    if args.include_ebu_only_sort:
        manifest["primary_variants"] = args.primary_variants
        manifest["diagnostics"] = "oof_and_timing_v1"
        manifest["primary_methods"] = [
            PRIMARY[family, label].name
            for family in args.families for label in args.primary_variants
        ]
    if args.new_only:
        manifest["search_scope"] = "new_only"
        manifest["search_variants"] = list(args.variant_result_files)
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    if args.dry_run:
        runs = len(cells) * len(args.opt_seeds) * len(args.variant_result_files)
        workers = ", ".join(f"{family}={limit}" for family, limit in limits.items())
        qr_detail = (
            f" | QR CPUs/fit: {qr_fit_settings(args, config, limits['qr'])['qr_fit_cpus']}"
            f" | QR search workers/group: {qr_search_worker_limit(args, limits['qr'])}"
            if "qr" in limits else ""
        )
        cpu_search_limit = cpu_search_worker_limit(args)
        cpu_detail = "".join(
            f" | {family} search workers/group: up to {cpu_search_limit}"
            for family in SHARED_CPU_FAMILIES if family in limits
        )
        print(
            f"{len(cells)} shared fits, {runs} searches, "
            f"{args.n_gen * args.pop_size} evaluations per search | workers: {workers}{qr_detail}{cpu_detail}"
        )
        print(content, end="")
        return 0

    output = args.output_dir.resolve()
    if args.new_only and not args.explicit_output_dir:
        existing = output / "manifest.json"
        same_manifest = existing.is_file() and existing.read_text(encoding="utf-8") == content
        full_problems = tuple(canonical_problem_name(name) for name in config["problem_names"])
        if not same_manifest and (args.problems != full_problems or existing.is_file()):
            output = output.with_name(f"{output.name}_{fingerprint}")
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((output / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != content:
            raise ValueError("Experiment configuration differs from this output directory's manifest.")
        if args.new_only:
            lock_run_problems(stack, args.results_csv_dir, cells)
        if not manifest_path.exists():
            temporary = output / ".manifest.tmp"
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(manifest_path)
        completed, failures, progress = run_cells(output, args, config, cells, fingerprint, limits)
        if args.new_only:
            temporary = output / ".failed_cells.csv.tmp"
            write_csv(temporary, failures)
            temporary.replace(output / "failed_cells.csv")
        else:
            diagnostics = COMBINED_DIAGNOSTICS if args.include_ebu_only_sort else COMBINED_DIAGNOSTICS[:1]
            for name in ("results.csv", *diagnostics):
                merge_csv_files(output / name, [group / name for group in completed])
    if progress.processed == progress.total:
        results = args.results_csv_dir.parent if args.new_only else output
        progress.complete(results)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
