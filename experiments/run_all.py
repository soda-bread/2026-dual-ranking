#!/usr/bin/env python3
"""Run the complete training-sample-size sensitivity experiment."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import sys
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.worker_runtime import (  # noqa: E402
    allocated_memory_gib as _allocated_memory_gib,
    group_log_path,
    initialize_worker_threads,
    redirect_process_output,
    set_worker_thread_environment,
    suppress_known_optional_dependency_warnings,
)
from experiments.progress import ProgressReporter  # noqa: E402
from experiments.method_registry import (  # noqa: E402
    DR_METHODS,
    EBU_DR_METHODS,
    METHOD_REGISTRY as STANDARD_METHODS,
    NORMAL_METHODS,
    OPTIONAL_PRIMARY_FAMILIES,
    OPTIONAL_PRIMARY_METHODS,
    OTHER_MOEA_METHODS,
)

# Spawned workers inherit these limits before importing NumPy, BLAS, or Torch.
set_worker_thread_environment(1)
suppress_known_optional_dependency_warnings()
# Batch experiments only write summary figures; never initialize an interactive
# display backend on login nodes, compute nodes, or local headless test runs.
os.environ.setdefault("MPLBACKEND", "Agg")

from experiments.sample_size_common import (
    LHS_SEEDS, METHOD_REGISTRY, OPT_SEEDS, PROBLEMS, TRAIN_SIZES, TEST_SIZE,
    PRIMARY_CATEGORIES, QR_MAX_OPTIMIZATION_WORKERS,
    append_rows, cleanup_model_storage, configure_method_settings, configure_qr_cpu_budget,
    has_required_candidate_archive, load_config_file, organize_cache_files,
    current_protocol_version, read_result_rows, reconcile_result_csvs, result_directory,
    result_optimizer_settings, result_protocol_version, run_group,
    run_predictor_family_group,
    valid_success, write_manifest,
)
from src.problem_specs import (
    DISCRETE_BENCHMARK_PROBLEMS,
    DISCRETE_DEFAULT_PROBLEMS,
    canonical_problem_name,
)
from experiments.sample_size_summary import summarize


OFFICIAL_SAMPLE_SIZES = (50, 100, 200, 400, 1000)
OFFICIAL_OFFLINE_SEEDS = tuple(range(1, 11))
OFFICIAL_OPTIMIZATION_SEEDS = tuple(range(1, 11))


def _auto_or_positive_int(value, name):
    if value is None or str(value).strip().lower() == "auto":
        return None
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be 'auto' or a positive integer.")
    return value


def _resolve_qr_parallelism(args, config, parser):
    """Resolve QR group and fit concurrency within the total CPU budget."""

    oof_override = getattr(args, "qr_oof_workers", None)
    try:
        requested_groups = _auto_or_positive_int(
            args.qr_max_workers
            if args.qr_max_workers is not None
            else config.get("qr_max_workers", "auto"),
            "qr_max_workers",
        )
        requested_inner = _auto_or_positive_int(
            args.qr_optimization_workers
            if args.qr_optimization_workers is not None
            else config.get("qr_optimization_workers", "auto"),
            "qr_optimization_workers",
        )
        requested_oof = _auto_or_positive_int(
            oof_override if oof_override is not None else config.get("qr_oof_workers", 1),
            "qr_oof_workers",
        ) or 1
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    memory_per_group = float(config.get("qr_memory_gb_per_group", 160.0))
    memory_reserve = float(config.get("qr_memory_reserve_gb", 32.0))
    max_group_cap = int(config.get("qr_max_group_cap", 2))
    max_fit_cpus = int(config.get("qr_max_fit_cpus", 4))
    if memory_per_group <= 0 or memory_reserve < 0 or max_group_cap < 1:
        parser.error("invalid QR automatic memory-planning configuration")
    if max_fit_cpus < 1:
        parser.error("qr_max_fit_cpus must be positive")

    detected_memory = _allocated_memory_gib(args.max_workers)
    usable_memory = max(0.0, (detected_memory or 0.0) - memory_reserve)
    memory_slots = max(1, int(usable_memory // memory_per_group))
    pipeline = getattr(args, "qr_pipeline", False)
    if pipeline:
        if args.max_workers < 2 or requested_groups not in (None, 2):
            parser.error("--qr-pipeline needs at least two CPUs and exactly two QR group slots")
        groups = 2
    elif requested_groups is None:
        groups = min(args.max_workers, max_group_cap, memory_slots)
    else:
        groups = min(args.max_workers, requested_groups)

    cpu_workers_per_group = max(1, args.max_workers // max(1, groups))
    args.qr_max_workers = max(1, int(groups))
    args.qr_fit_cpus = min(max_fit_cpus, cpu_workers_per_group)
    # Keep one fit available and use the memory budget to cap additional OOF fits.
    fit_memory_slots = max(
        1, memory_slots - 1 if pipeline else memory_slots // args.qr_max_workers
    )
    args.qr_oof_workers = min(
        requested_oof,
        cpu_workers_per_group // args.qr_fit_cpus,
        fit_memory_slots,
    )
    optimizer_budget = cpu_workers_per_group
    if pipeline:
        optimizer_budget = args.max_workers - args.qr_fit_cpus * args.qr_oof_workers
    args.qr_optimization_workers = min(
        QR_MAX_OPTIMIZATION_WORKERS,
        requested_inner if requested_inner is not None else optimizer_budget,
        optimizer_budget,
    )
    args.qr_detected_memory_gib = detected_memory
    args.qr_memory_gb_per_group = memory_per_group
    args.qr_memory_reserve_gb = memory_reserve
    config["qr_max_workers"] = args.qr_max_workers
    config["qr_optimization_workers"] = args.qr_optimization_workers
    config["qr_oof_workers"] = args.qr_oof_workers
    config["qr_fit_cpus"] = args.qr_fit_cpus


def comma_values(value, cast=str):
    if value is None:
        return None
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


# The ranking variants of every surrogate run on continuous and discrete
# problems alike.
DISCRETE_PRIMARY_METHODS = (*NORMAL_METHODS, *DR_METHODS, *EBU_DR_METHODS)


def method_supports_problem(method, problem):
    """Discrete tasks run the four ranking variants and the baselines."""

    if problem not in DISCRETE_BENCHMARK_PROBLEMS:
        return True
    if method in DISCRETE_PRIMARY_METHODS:
        return True
    spec = STANDARD_METHODS.get(method)
    return spec is not None and spec.category == "baseline"


def methods_for_problem(args, problem):
    return [method for method in args.methods if method_supports_problem(method, problem)]


def parse_args(argv=None, *, other_moea=False, discrete_benchmark=False):
    experiment = "discrete_benchmark" if discrete_benchmark else ("other_MOEA" if other_moea else None)
    if discrete_benchmark:
        description = "Run the discrete benchmarks with the primary offline sample sizes."
    elif other_moea:
        description = "Compare paired NSGA-II, NSGA-III and SMS-EMOA variants at official-pool N=100."
    else:
        description = __doc__
    parser = argparse.ArgumentParser(description=description)
    config_name = "config_official_pool.yaml" if experiment else "config.yaml"
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().with_name(config_name))
    parser.add_argument("--problems", help="comma-separated problem names")
    parser.add_argument("--methods", help="comma-separated registry method names")
    parser.add_argument("--train-sizes")
    parser.add_argument("--lhs-seeds")
    parser.add_argument(
        "--offline-seeds",
        help="alias for --lhs-seeds; controls official-pool subset/model seeds",
    )
    parser.add_argument("--opt-seeds")
    parser.add_argument(
        "--dataset-source",
        choices=("lhs", "official_pool"),
        help="data source (default: config; legacy default is lhs)",
    )
    parser.add_argument("--subset-cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--paired-resume", action="store_true", default=other_moea,
        help="rerun a primary family cell unless all requested rows share one recorded surrogate fit",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "deprecated compatibility flag; failed rows are always retried "
            "when --resume is enabled"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-workers",
        type=int,
        help=(
            "total CPU budget; for QR this is split automatically between "
            "resident groups and their optimization workers"
        ),
    )
    parser.add_argument(
        "--tabpfn-max-workers",
        type=int,
        help="maximum concurrent TabPFN groups (default: config value, capped separately)",
    )
    parser.add_argument(
        "--qr-max-workers",
        type=int,
        help="manual override for concurrent QR groups (default: automatic)",
    )
    parser.add_argument(
        "--qr-optimization-workers",
        type=int,
        help=(
            "manual override for one-CPU optimizer processes per QR group "
            f"(default: automatic, capped at {QR_MAX_OPTIMIZATION_WORKERS})"
        ),
    )
    parser.add_argument("--qr-oof-workers", type=int, help="concurrent QR calibration fits per group (default: 1)")
    parser.add_argument("--qr-pipeline", action="store_true", help="overlap one QR optimization group with the next group's fitting")
    parser.add_argument("--n-gen", type=int,
                        help="optimizer generations (exposed for smoke testing)")
    parser.add_argument("--pop-size", type=int,
                        help="optimizer population size (exposed for smoke testing)")
    args = parser.parse_args(argv)
    root_config = load_config_file(args.config)
    configure_method_settings(root_config)
    args.root_config = root_config
    config = root_config.get("sample_size_ablation", {})
    args.dataset_source = (
        args.dataset_source
        or str(config.get("dataset_source", root_config.get("dataset_source", "lhs")))
    ).strip().lower()
    requested_problems = comma_values(args.problems)
    if discrete_benchmark:
        requested_problems = [canonical_problem_name(name) for name in (requested_problems or ())]
        available_problems = DISCRETE_BENCHMARK_PROBLEMS
        default_problems = DISCRETE_DEFAULT_PROBLEMS
    else:
        default_problems = root_config.get("problem_names", PROBLEMS)
        available_problems = PROBLEMS
        if args.dataset_source == "official_pool" and not other_moea:
            available_problems = (*PROBLEMS, *DISCRETE_BENCHMARK_PROBLEMS)
            if requested_problems:
                requested_problems = [canonical_problem_name(name) for name in requested_problems]
    args.problems = requested_problems or list(default_problems)
    requested_methods = comma_values(args.methods)
    disabled_methods = {
        str(method) for method in config.get("disabled_methods", ())
    }
    # Not part of a default plan.  other_MOEA.py is the comparison of Normal
    # with EBU-DR, so it keeps EBU-DR and leaves out the optional families.
    if other_moea:
        disabled_methods.update(
            name for name, spec in OTHER_MOEA_METHODS.items()
            if spec.family in OPTIONAL_PRIMARY_FAMILIES
        )
    else:
        disabled_methods.update(OPTIONAL_PRIMARY_METHODS)
    if discrete_benchmark:
        available_methods = DISCRETE_PRIMARY_METHODS
    else:
        available_methods = OTHER_MOEA_METHODS if other_moea else STANDARD_METHODS
    args.methods = requested_methods or [
        method for method in available_methods if method not in disabled_methods
    ]
    if args.dataset_source == "official_pool":
        configured_train_sizes = config.get(
            "offline_sample_sizes",
            OFFICIAL_SAMPLE_SIZES,
        )
        configured_offline_seeds = config.get(
            "offline_seeds",
            OFFICIAL_OFFLINE_SEEDS,
        )
        configured_opt_seeds = config.get(
            "optimization_seeds",
            OFFICIAL_OPTIMIZATION_SEEDS,
        )
    else:
        configured_train_sizes = config.get("train_sizes", TRAIN_SIZES)
        configured_offline_seeds = config.get("lhs_seeds", LHS_SEEDS)
        configured_opt_seeds = config.get("opt_seeds", OPT_SEEDS)
    default_train_sizes = [100] if other_moea else list(configured_train_sizes)
    args.train_sizes = comma_values(args.train_sizes, int) or default_train_sizes
    if experiment and args.dataset_source != "official_pool":
        parser.error(f"{experiment} requires --dataset-source official_pool")
    if other_moea and args.train_sizes != [100]:
        parser.error("other_MOEA only supports N=100")
    cli_offline_seeds = args.offline_seeds or args.lhs_seeds
    args.lhs_seeds = comma_values(cli_offline_seeds, int) or list(configured_offline_seeds)
    args.opt_seeds = comma_values(args.opt_seeds, int) or list(configured_opt_seeds)
    args.n_gen = args.n_gen if args.n_gen is not None else int(config.get("n_gen", root_config.get("n_gen", 100)))
    args.pop_size = args.pop_size if args.pop_size is not None else int(config.get("pop_size", root_config.get("pop_size", 100)))
    args.max_workers = args.max_workers if args.max_workers is not None else int(config.get("max_workers", 1))
    args.tabpfn_max_workers = (
        args.tabpfn_max_workers
        if args.tabpfn_max_workers is not None
        else int(config.get("tabpfn_max_workers", 5))
    )
    _resolve_qr_parallelism(args, config, parser)
    if args.output_dir is None:
        if experiment:
            args.output_dir = REPO_ROOT / "output" / experiment
        else:
            configured_output = Path(config.get("output_dir", "results"))
            args.output_dir = configured_output if configured_output.is_absolute() else args.config.parent / configured_output
    if args.subset_cache_dir is None:
        configured_cache = Path(config.get("subset_cache_dir", "data_subsets"))
        args.subset_cache_dir = (
            configured_cache
            if configured_cache.is_absolute()
            else args.config.parent / configured_cache
        )
    unknown_problems = sorted(set(args.problems) - set(available_problems))
    unknown_methods = sorted(set(args.methods) - set(available_methods))
    if unknown_problems:
        parser.error(f"unknown problems: {unknown_problems}")
    if unknown_methods:
        parser.error(f"unknown methods: {unknown_methods}")
    if set(args.problems).intersection(DISCRETE_BENCHMARK_PROBLEMS):
        if args.dataset_source != "official_pool":
            parser.error("discrete problems require --dataset-source official_pool")
        # A run over continuous and discrete problems keeps every method and
        # schedules each one on the problems it supports.
        unsupported = sorted(
            method for method in args.methods
            if not any(method_supports_problem(method, problem) for problem in args.problems)
        )
        if unsupported:
            parser.error(f"methods without discrete benchmark support: {unsupported}")
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    if args.tabpfn_max_workers < 1:
        parser.error("--tabpfn-max-workers must be at least 1")
    if args.qr_max_workers < 1:
        parser.error("--qr-max-workers must be at least 1")
    if args.qr_optimization_workers < 1:
        parser.error("--qr-optimization-workers must be at least 1")
    if args.n_gen < 1:
        parser.error("--n-gen must be at least 1")
    if args.pop_size < 2:
        parser.error("--pop-size must be at least 2")
    if args.dataset_source not in {"lhs", "official_pool"}:
        parser.error("dataset_source must be 'lhs' or 'official_pool'")
    return args


def _key(
    dataset_source,
    protocol_version,
    n_gen,
    pop_size,
    problem,
    method,
    training_size,
    lhs_seed,
    opt_seed,
):
    return (
        str(dataset_source),
        str(protocol_version),
        int(n_gen),
        int(pop_size),
        problem,
        method,
        int(training_size),
        int(lhs_seed),
        int(opt_seed),
    )


def build_plan(args):
    from src.metrics import evaluation_references_are_current

    existing = read_result_rows(args.output_dir) if args.resume else []
    successful = {
        _key(
            row.get("dataset_source") or "lhs",
            result_protocol_version(row),
            *result_optimizer_settings(row),
            row["problem"],
            row["method"],
            row["training_size"],
            row["lhs_seed"],
            row["opt_seed"],
        ): row.get("surrogate_fit_id")
        for row in existing
        if (
            valid_success(row)
            and evaluation_references_are_current(row)
            and has_required_candidate_archive(args.output_dir, row)
        )
    }
    primary_methods = {}
    if getattr(args, "paired_resume", False):
        for method in args.methods:
            spec = METHOD_REGISTRY[method]
            if spec.category in PRIMARY_CATEGORIES:
                primary_methods.setdefault(spec.family, []).append(method)
    groups = []
    skipped = 0
    for problem, size, lhs_seed in itertools.product(
        args.problems, args.train_sizes, args.lhs_seeds
    ):
        keys = {
            method: {
                seed: _key(
                    args.dataset_source, current_protocol_version(args.dataset_source, method, problem),
                    args.n_gen, args.pop_size, problem, method, size, lhs_seed, seed,
                ) for seed in args.opt_seeds
            } for method in methods_for_problem(args, problem)
        }
        paired_pending = set()
        for methods in primary_methods.values():
            methods = [method for method in methods if method in keys]
            if not methods:
                continue
            fit_ids = {successful.get(key) for method in methods for key in keys[method].values()}
            if len(fit_ids) != 1 or not next(iter(fit_ids), None):
                paired_pending.update(methods)
        for method, seed_keys in keys.items():
            pending = tuple(
                seed for seed, key in seed_keys.items()
                if method in paired_pending or key not in successful
            )
            skipped += len(seed_keys) - len(pending)
            if pending:
                groups.append((problem, size, lhs_seed, method, pending))
    return groups, skipped


def build_execution_stages(args, payloads):
    """Bundle primary methods by surrogate family and offline-data cell."""

    payloads = tuple(payloads)
    payloads_by_method = {
        method: tuple(payload for payload in payloads if payload[4] == method)
        for method in args.methods
    }
    stages = []
    seen = set()
    category_order = {"normal": 0, "dr": 1, "ebu_dr": 2, "ebu_only_sort": 3}
    for method in args.methods:
        spec = METHOD_REGISTRY[method]
        is_primary = spec.category in category_order
        stage_key = ("family", spec.family) if is_primary else ("method", method)
        if stage_key in seen:
            continue
        seen.add(stage_key)
        if not is_primary:
            method_payloads = payloads_by_method[method]
            if method_payloads:
                stages.append({
                    "kind": "method",
                    "name": method,
                    "payloads": method_payloads,
                    "worker_limit": (
                        args.tabpfn_max_workers
                        if spec.family == "tabpfn"
                        else args.max_workers
                    ),
                })
            continue

        family_methods = sorted(
            (
                selected
                for selected in args.methods
                if METHOD_REGISTRY[selected].family == spec.family
                and METHOD_REGISTRY[selected].category in category_order
            ),
            key=lambda selected: category_order[METHOD_REGISTRY[selected].category],
        )
        cell_payloads = {}
        for selected in family_methods:
            for payload in payloads_by_method[selected]:
                cell_payloads.setdefault(payload[1:4], {})[selected] = payload
        bundled = []
        for cell in sorted(cell_payloads):
            methods_for_cell = cell_payloads[cell]
            first = next(iter(methods_for_cell.values()))
            method_opt_seeds = tuple(
                (selected, methods_for_cell[selected][5])
                for selected in family_methods
                if selected in methods_for_cell
            )
            bundled.append((
                first[0],
                first[1],
                first[2],
                first[3],
                spec.family,
                method_opt_seeds,
                *first[6:],
            ))
        if bundled:
            stages.append({
                "kind": "family",
                "name": spec.family,
                "payloads": tuple(bundled),
                "worker_limit": (
                    min(args.max_workers, getattr(args, "qr_max_workers", 2))
                    if spec.family == "qr"
                    else args.max_workers
                ),
            })
    return stages


def _release_worker_memory():
    """Release cyclic garbage and any already-loaded PyTorch CUDA cache."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    cuda = getattr(torch, "cuda", None)
    try:
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        # Cleanup must never turn a completed experiment into a failed run.
        pass


def _execute(payload):
    initialize_worker_threads(1)
    (
        output_dir,
        problem,
        size,
        lhs_seed,
        method,
        seeds,
        n_gen,
        pop_size,
        dataset_source,
        subset_cache_dir,
        all_sample_sizes,
        root_config,
    ) = payload
    configure_method_settings(root_config)
    log_path = group_log_path(output_dir, problem, size, lhs_seed, method)
    with redirect_process_output(log_path) as log_handle:
        print(
            f"\n=== source={dataset_source} | problem={problem} | N={size} | "
            f"offline_seed={lhs_seed} | "
            f"method={method} | opt={list(seeds)} | pid={os.getpid()} ===",
            file=log_handle,
            flush=True,
        )
        try:
            result = run_group(
                Path(output_dir),
                problem,
                size,
                lhs_seed,
                method,
                seeds,
                n_gen,
                pop_size,
                dataset_source=dataset_source,
                subset_cache_root=Path(subset_cache_dir),
                all_sample_sizes=all_sample_sizes,
            )
            rows = result[0]
            success_count = sum(row.get("status") == "success" for row in rows)
            print(
                f"=== worker completed | success={success_count} | "
                f"failed={len(rows) - success_count} ===",
                file=log_handle,
                flush=True,
            )
            return result
        except Exception:
            _release_worker_memory()
            raise


def _execute_primary_family(payload, paired_resume=False):
    (
        output_dir,
        problem,
        size,
        lhs_seed,
        family,
        method_opt_seeds,
        n_gen,
        pop_size,
        dataset_source,
        subset_cache_dir,
        all_sample_sizes,
        root_config,
    ) = payload
    fit_threads = (
        int(
            (root_config.get("sample_size_ablation") or {}).get(
                "qr_fit_cpus", 1
            )
        )
        if family == "qr"
        else 1
    )
    initialize_worker_threads(fit_threads)
    configure_method_settings(root_config)
    method_label = " -> ".join(method for method, _ in method_opt_seeds)
    categories = {METHOD_REGISTRY[method].category for method, _ in method_opt_seeds}
    ebu_suffix = "_ebu_only_sort" if "ebu_only_sort" in categories else ""
    log_path = group_log_path(
        output_dir,
        problem,
        size,
        lhs_seed,
        f"{family}_shared_normal_dr_ebu_dr{ebu_suffix}",
    )
    with redirect_process_output(log_path) as log_handle:
        print(
            f"\n=== source={dataset_source} | problem={problem} | N={size} | "
            f"offline_seed={lhs_seed} | surrogate={family} | "
            f"methods={method_label} | pid={os.getpid()} ===",
            file=log_handle,
            flush=True,
        )
        try:
            result = run_predictor_family_group(
                Path(output_dir),
                problem,
                size,
                lhs_seed,
                method_opt_seeds,
                n_gen,
                pop_size,
                dataset_source=dataset_source,
                subset_cache_root=Path(subset_cache_dir),
                all_sample_sizes=all_sample_sizes,
                replace_paired=paired_resume,
                optimization_workers=(
                    int(
                        (root_config.get("sample_size_ablation") or {}).get(
                            "qr_optimization_workers", QR_MAX_OPTIMIZATION_WORKERS
                        )
                    )
                    if family == "qr"
                    else 1
                ),
            )
            rows = result[0]
            success_count = sum(row.get("status") == "success" for row in rows)
            print(
                f"=== shared-surrogate worker completed | success={success_count} | "
                f"failed={len(rows) - success_count} ===",
                file=log_handle,
                flush=True,
            )
            return result
        except Exception:
            _release_worker_memory()
            raise


def _execute_sequence(payloads, kind="method", paired_resume=False):
    rows = []
    for payload in payloads:
        method_rows, model_objects = (
            _execute_primary_family(payload, paired_resume) if kind == "family" else _execute(payload)
        )
        try:
            append_rows(Path(payload[0]), method_rows)
        finally:
            cleanup_model_storage(model_objects)
            del model_objects
            _release_worker_memory()
        rows.extend(method_rows)
    return rows


def _initialize_qr_pipeline_worker(fit_gate, available_cpus, cpu_changed, fit_cpus):
    initialize_worker_threads(1)
    configure_qr_cpu_budget(fit_gate, available_cpus, cpu_changed, fit_cpus)


def _payload_progress_label(payload, kind):
    method_label = (
        " -> ".join(method for method, _ in payload[5])
        if kind == "family"
        else payload[4]
    )
    return (
        f"{payload[1]} | N={payload[2]} | "
        f"offline_seed={payload[3]} | {method_label}"
    )


def main(argv=None, *, other_moea=False, discrete_benchmark=False):
    args = parse_args(argv, other_moea=other_moea, discrete_benchmark=discrete_benchmark)
    runs_per_pair = len(args.train_sizes) * len(args.lhs_seeds) * len(args.opt_seeds)
    method_counts = [len(methods_for_problem(args, problem)) for problem in args.problems]
    total = runs_per_pair * sum(method_counts)
    if not args.dry_run:
        discrete_problems = [name for name in args.problems if name in DISCRETE_BENCHMARK_PROBLEMS]
        if discrete_problems:
            from src.discrete_benchmark import (
                check_discrete_oracle_assets,
                check_official_discrete_data,
            )

            try:
                check_official_discrete_data(discrete_problems)
                check_discrete_oracle_assets(discrete_problems)
            except FileNotFoundError as error:
                raise SystemExit(str(error)) from error
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "logs").mkdir(exist_ok=True)
        result_directory(args.output_dir).mkdir(exist_ok=True)
        organize_cache_files(args.output_dir)
        reconcile_result_csvs(args.output_dir)
    groups, skipped = build_plan(args)
    pending = sum(len(group[-1]) for group in groups)
    payloads = [
        (
            str(args.output_dir),
            *group,
            args.n_gen,
            args.pop_size,
            args.dataset_source,
            str(args.subset_cache_dir),
            tuple(args.train_sizes),
            args.root_config,
        )
        for group in groups
    ]
    execution_stages = build_execution_stages(args, payloads)
    if args.dry_run:
        print(f"Problems: {len(args.problems)} | methods: {len(args.methods)}")
        print(f"Config: {args.config}")
        print(f"Dataset source: {args.dataset_source}")
        print(
            f"Optimizer: max_gen={args.n_gen} | population_size={args.pop_size}"
        )
        # Discrete problems run fewer methods, so list each problem count.
        pairs = " + ".join(
            f"{method_counts.count(count)} problems × {count} methods"
            for count in sorted(set(method_counts), reverse=True)
        )
        print(f"Total optimization tasks: {total} = ({pairs}) × "
              f"{len(args.train_sizes)} sizes × {len(args.lhs_seeds)} offline seeds × "
              f"{len(args.opt_seeds)} optimizer seeds")
        worker_groups = sum(len(stage["payloads"]) for stage in execution_stages)
        shared_groups = sum(
            len(stage["payloads"])
            for stage in execution_stages
            if stage["kind"] == "family"
        )
        print(
            f"Pending: {pending} | skipped by resume: {skipped} | "
            f"worker groups: {worker_groups} | "
            f"shared-surrogate fits: {shared_groups}"
        )
        print(
            "QR parallelism: "
            f"groups={min(args.max_workers, args.qr_max_workers)} | "
            f"optimizer workers/group={args.qr_optimization_workers} | "
            f"EBU fits/group={args.qr_oof_workers} | "
            f"fit CPUs/group={args.qr_fit_cpus} | "
            f"pipeline={'on' if args.qr_pipeline else 'off'} | "
            "detected memory="
            f"{args.qr_detected_memory_gib if args.qr_detected_memory_gib is not None else 'unavailable'} GiB"
        )
        for problem, size, lhs_seed, method, seeds in groups:
            print(
                f"  {problem} | N={size} | offline_seed={lhs_seed} | "
                f"{method} | opt={list(seeds)}"
            )
        return 0

    write_manifest(args.output_dir, {
        "config": str(args.config.resolve()),
        "method_settings": {
            key: args.root_config[key]
            for key in ("dr_quantile", "dual_ranking_quantile", "ebu_dr", "bnn", "ddmoea_gan")
            if key in args.root_config
        },
        "dataset_source": args.dataset_source,
        "protocol_version": current_protocol_version(args.dataset_source),
        "subset_cache_dir": str(args.subset_cache_dir.resolve()),
        "problems": args.problems, "methods": args.methods,
        "train_sizes": args.train_sizes, "offline_seeds": args.lhs_seeds,
        "opt_seeds": args.opt_seeds,
        "paired_resume": args.paired_resume,
        "test_size": (
            "official_test_pool"
            if args.dataset_source == "official_pool"
            else TEST_SIZE
        ),
        "n_gen": args.n_gen,
        "pop_size": args.pop_size, "total_tasks": total,
        "max_workers": args.max_workers,
        "tabpfn_max_workers": args.tabpfn_max_workers,
        "qr_max_workers": args.qr_max_workers,
        "qr_optimization_workers": args.qr_optimization_workers,
        "qr_oof_workers": args.qr_oof_workers,
        "qr_pipeline": args.qr_pipeline,
        "qr_fit_cpus": args.qr_fit_cpus,
        "qr_detected_memory_gib": args.qr_detected_memory_gib,
        "qr_memory_gb_per_group": args.qr_memory_gb_per_group,
        "qr_memory_reserve_gb": args.qr_memory_reserve_gb,
    })
    progress = ProgressReporter(total, skipped)

    def record_progress(rows, label, write_results=True):
        if write_results:
            append_rows(args.output_dir, rows)
        success_count = sum(row.get("status") == "success" for row in rows)
        failed_count = len(rows) - success_count
        progress.record(success_count, failed_count, label)

    progress.start()
    # Primary stages are grouped by surrogate family. Each worker trains one
    # final surrogate per offline-data cell, then runs the requested variants.
    # Non-primary methods retain their independent method stages.
    for stage in execution_stages:
        stage_payloads = stage["payloads"]
        stage_workers = min(stage["worker_limit"], len(stage_payloads))
        is_qr_stage = stage["kind"] == "family" and stage["name"] == "qr"

        # AutoGluon and its native dependencies do not reliably return all
        # resident memory to the OS after a fitted QR group is cleaned up.
        # Never reuse an outer QR process for another offline-data cell: run
        # one offline-data cell per process. A pipeline replaces workers as
        # they finish, while the standard path releases them after each batch.
        if is_qr_stage:
            batches = (stage_payloads,) if args.qr_pipeline else (
                stage_payloads[start:start + stage_workers]
                for start in range(0, len(stage_payloads), stage_workers)
            )
            for batch in batches:
                active_label = "not-yet-reported QR task"
                try:
                    context = mp.get_context("spawn")
                    options = {"initializer": initialize_worker_threads, "initargs": (1,)}
                    if args.qr_pipeline:
                        options = {
                            "initializer": _initialize_qr_pipeline_worker,
                            "initargs": (
                                context.Lock(), context.Value("i", args.max_workers, lock=False),
                                context.Condition(), args.qr_fit_cpus * args.qr_oof_workers,
                            ),
                            "max_tasks_per_child": 1,
                        }
                    with ProcessPoolExecutor(
                        max_workers=min(stage_workers, len(batch)),
                        mp_context=context,
                        **options,
                    ) as executor:
                        future_labels = {
                            executor.submit(
                                _execute_sequence,
                                (payload,),
                                stage["kind"],
                                args.paired_resume,
                            ): _payload_progress_label(payload, stage["kind"])
                            for payload in batch
                        }
                        for future in as_completed(future_labels):
                            active_label = future_labels[future]
                            record_progress(
                                future.result(),
                                active_label,
                                write_results=False,
                            )
                except BrokenProcessPool:
                    print(
                        "[worker-pool-failed] A QR worker or optimization "
                        f"subprocess exited unexpectedly while processing {active_label}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    print(
                        "Completed CSV rows were already saved. Check the "
                        "matching worker log and SLURM MaxRSS/OUT_OF_MEMORY, "
                        "then rerun with --resume. If this was OOM, reduce "
                        "--qr-optimization-workers or --qr-max-workers.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2
            continue

        if stage_workers == 1:
            for payload in stage_payloads:
                rows, model_objects = (
                    _execute_primary_family(payload, args.paired_resume)
                    if stage["kind"] == "family" else _execute(payload)
                )
                try:
                    label = _payload_progress_label(payload, stage["kind"])
                    record_progress(rows, label)
                finally:
                    cleanup_model_storage(model_objects)
                    del model_objects
                    _release_worker_memory()
            continue

        context = mp.get_context("spawn")
        active_label = "not-yet-reported task"
        try:
            with ProcessPoolExecutor(
                max_workers=stage_workers,
                mp_context=context,
                initializer=initialize_worker_threads,
                initargs=(1,),
            ) as executor:
                future_labels = {}
                for payload in stage_payloads:
                    future = executor.submit(
                        _execute_sequence,
                        (payload,),
                        stage["kind"],
                        args.paired_resume,
                    )
                    future_labels[future] = _payload_progress_label(
                        payload, stage["kind"]
                    )
                for future in as_completed(future_labels):
                    active_label = future_labels[future]
                    record_progress(
                        future.result(),
                        active_label,
                        write_results=False,
                    )
        except BrokenProcessPool:
            print(
                "[worker-pool-failed] A worker exited without a Python "
                f"exception while processing the {stage['name']} stage "
                f"(observed while waiting for: {active_label}).",
                file=sys.stderr,
                flush=True,
            )
            print(
                "Completed CSV rows were already saved. Check the matching "
                f"{args.output_dir / 'logs'}/*.log and the SLURM job's "
                "MaxRSS/OUT_OF_MEMORY status, then rerun the same command "
                "with --resume. If SLURM reports OOM, reduce --max-workers.",
                file=sys.stderr,
                flush=True,
            )
            return 2
    summarize(
        args.output_dir, args.output_dir / "summary",
        method_settings=args.root_config, diagnostics_only=True,
    )
    progress.complete(args.output_dir)
    return 1 if progress.total_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
