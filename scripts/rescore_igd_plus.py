#!/usr/bin/env python3
"""Recompute candidate metrics and write resumable CSV exports."""

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from pymoo.indicators.hv import HV

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from experiments.method_registry import METHOD_REGISTRY
from experiments.result_recording import LEGACY_SURROGATE_METRIC_FIELDS
from experiments.sample_size_summary import result_paths
from src.metrics import candidate_metric_context, evaluate_final_candidates, score_objectives
from src.official_pool import load_official_pool
from src.problem_specs import get_problem_spec


CHECKPOINT_INTERVAL = 100
QI_BASELINES = {
    "prob_rvea": "Prob-RVEA",
    "prob_moead": "Prob-MOEA/D",
    "tgpr_mo": "TGPR-MO",
    "ddmoea_gan": "DDMOEA-GAN",
}
QI_RESULT_TABLES = {
    "main_experiment": "results/main/results_main.csv.gz",
    "dataset_size_sensitivity": "results/dataset_size_sensitivity/results_dataset_size.csv.gz",
}
_metric_contexts = {}


@lru_cache(maxsize=32)
def _legacy_metric_bounds(problem, objective_min, objective_max):
    lower = np.asarray(json.loads(objective_min), dtype=float)
    upper = np.asarray(json.loads(objective_max), dtype=float)
    n_obj = get_problem_spec(problem).n_obj
    if lower.shape != (n_obj,) or upper.shape != (n_obj,) or not np.all(upper > lower):
        raise ValueError("Invalid stored objective bounds.")
    if not np.isfinite([lower, upper]).all():
        raise ValueError("Stored objective bounds must be finite.")
    return lower, upper


def _official_metric_context(problem):
    task, arrays = load_official_pool(problem)
    values = arrays["Y_pool"]
    context = candidate_metric_context(
        problem, task.problem, values, fallback_reference_values=values,
    )
    pool_hash = hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()
    return context, pool_hash


def _set_metric_contexts(contexts):
    global _metric_contexts
    _metric_contexts = contexts


def _candidate_path(roots, row):
    if recorded := row.get("candidate_file"):
        path = Path(recorded)
        if path.is_absolute() and path.is_file():
            return path
        if ".." in path.parts:
            raise ValueError(f"Unexpected candidate_file path {recorded!r}.")
        if "candidates" in path.parts[:-1]:
            parent_index = max(i for i, part in enumerate(path.parts[:-1]) if part == "candidates")
            relative = Path(*path.parts[parent_index + 1:])
        elif path.is_absolute() or len(path.parts) == 1:
            relative = Path(row["method"]) / path.name
        else:
            relative = path
    else:
        # Older CSVs can be joined to the exact unversioned run filename.
        seed = row.get("offline_seed") or row.get("lhs_seed")
        if not seed:
            raise ValueError("Cannot locate candidate without an offline seed.")
        filename = f"{row['problem']}_N{row['training_size']}_offline{seed}_opt{row['opt_seed']}.npz"
        relative = Path(row["method"]) / filename

    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid relative candidate path {relative}.")
    choices = [root / relative for root in roots]
    if len(choices) == 1:
        return choices[0]
    matches = {path.resolve() for path in choices if path.is_file()}
    if len(matches) > 1:
        raise ValueError(f"Ambiguous candidate {relative}: {', '.join(map(str, sorted(matches)))}")
    return next(iter(matches), choices[0])


def _archive_matches(row, real, mse):
    lower, upper = _legacy_metric_bounds(row["problem"], row["objective_min"], row["objective_max"])
    count = int(row["number_of_feasible_solutions"])
    if real.shape != (count, len(lower)):
        return False
    reference = np.asarray(json.loads(row["hv_reference_point_normalized"]), dtype=float)
    if reference.shape != lower.shape or not np.isfinite(reference).all():
        return False
    hv, _ = score_objectives(real, HV(ref_point=reference), None, lower, upper)
    recorded_hv = float(row.get("HVreal") or "nan")
    if not np.isclose(hv, recorded_hv, rtol=1e-8, atol=1e-10):
        return False
    if np.isfinite(mse):
        recorded_mse = float(row.get("MSEsur_real") or "nan")
        if np.isfinite(recorded_mse) and not np.isclose(mse, recorded_mse, rtol=1e-8, atol=1e-10):
            return False
    return True


def _rescore(row, path, metrics, aliases=(), qi_source=None):
    if qi_source is None:
        with np.load(path, allow_pickle=False) as saved:
            real = saved["F_real"]
            surrogate = saved.get("F_surrogate")
    else:
        from experiment_runner.solution_store import read_solution_rows

        record, base_dir = qi_source
        candidates = read_solution_rows(record, base_dir)
        objectives = range(1, get_problem_spec(row["problem"]).n_obj + 1)
        columns = [[f"{prefix}_{i}" for i in objectives] for prefix in ("f_true", "f_pred")]
        if not all(name in candidates for names in columns for name in names):
            raise ValueError(f"Missing QI objective columns for {row['run_id']} in {path}.")
        real, surrogate = (candidates[names].to_numpy(dtype=float) for names in columns)
    if real.ndim != 2 or not len(real):
        raise ValueError(f"Invalid true objective array in {path}.")
    evaluation = evaluate_final_candidates(None, None, metrics, surrogate_y=surrogate, real_y=real)
    if len(evaluation["real_y"]) != len(real):
        raise ValueError(f"Non-finite archived objectives in {path}.")
    mse = evaluation["MSEsur_real"]
    check_mse = mse if aliases else np.nan
    if qi_source is None and not _archive_matches(row, real, check_mse):
        if any(_archive_matches(alias, real, mse) for alias in aliases):
            return None
        raise ValueError(f"Candidate archive disagrees with the recorded metrics for {path}.")

    return {
        "HVreal": evaluation["HVreal"],
        "hv_reference_point_normalized": json.dumps(evaluation["normalized_ref"].tolist()),
        "IGDplus": evaluation["IGDplus"],
        "igdplus_reference_source": evaluation["igd_source"],
        "MSEsur_real": mse,
        "objective_min": json.dumps(evaluation["objective_min"].tolist()),
        "objective_max": json.dumps(evaluation["objective_max"].tolist()),
        "objective_normalization_source": "official_training_pool_evaluation_only",
    }


def _rescore_task(task):
    _, row, path, aliases, qi_source = task
    return _rescore(row, path, _metric_contexts[row["problem"]], aliases, qi_source)


def _rescore_updates(pending, workers, contexts):
    if workers <= 1:
        _set_metric_contexts(contexts)
        yield from map(_rescore_task, pending)
        return

    chunksize = max(1, min(16, len(pending) // workers))
    batch_size = workers * chunksize * 2
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_set_metric_contexts, initargs=(contexts,),
    ) as executor:
        # Bound the number of rows queued for serialization on large archives.
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            yield from executor.map(_rescore_task, batch, chunksize=chunksize)


def _output_filename(method):
    spec = METHOD_REGISTRY.get(method)
    family = spec.family if spec else re.sub(r"[^a-z0-9]+", "_", method.lower()).strip("_")
    if not family:
        raise ValueError(f"Invalid method name {method!r}.")
    return f"results_{family}.csv"


def _input_signature(inputs, candidate_roots):
    sources = []
    for path in inputs:
        info = path.stat()
        sources.append([str(path.resolve()), info.st_size, info.st_mtime_ns])
    return {"inputs": sources, "candidate_roots": [str(path.resolve()) for path in candidate_roots]}


def _read_qi_sources(directories):
    directories = list(dict.fromkeys(path.resolve() for path in directories))
    output_root = directories[0].parent.parent
    solutions_root = output_root / "opt_solutions"
    if any(path.parent != solutions_root or path.name not in QI_RESULT_TABLES for path in directories):
        raise ValueError("QI solution directories must be main_experiment or dataset_size_sensitivity under the same opt_solutions folder.")
    qi_project = output_root.parent
    if not (qi_project / "experiment_runner" / "solution_store.py").is_file():
        raise ValueError(f"Cannot find the QI candidate reader under {qi_project}.")
    sys.path.append(str(qi_project))

    tables = [output_root / QI_RESULT_TABLES[path.name] for path in directories]
    table_signature = _input_signature(tables, directories)
    rows, archives, identities = [], {}, set()
    archive_files = set()
    required = {
        "method", "problem", "run_id", "run_status", "valid_result", "sample_size",
        "offline_dataset_seed", "optimizer_seed", "solution_file", "solution_index_file",
        "solution_block_id", "solution_count",
    }
    for directory, table in zip(directories, tables):
        expected_index = (output_root / "records" / directory.name / "solution_index.sqlite3").resolve()
        with gzip.open(table, "rt", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing QI run or solution columns in {table}.")
            for record in reader:
                method = QI_BASELINES.get(record["method"])
                if method is None or record.get("optimization_reused", "").lower() == "true":
                    continue
                success = record["run_status"] == "completed" and record["valid_result"].lower() == "true"
                solution = index = None
                if success:
                    solution = (table.parent / record["solution_file"]).resolve()
                    if directory.name == "dataset_size_sensitivity" and solution.parent == solutions_root / "main_experiment":
                        continue  # N=100 is already represented by the main archive.
                    index = (table.parent / record["solution_index_file"]).resolve()
                    if solution.parent != directory or index != expected_index or not record["solution_block_id"]:
                        raise ValueError(f"Unexpected QI archive link for {record['run_id']} in {table}.")
                    record["solution_count"] = int(record["solution_count"])
                    archives[len(rows)] = (solution, (record, table.parent))
                    archive_files.update((solution, index))

                identity = (method, record["problem"], record["sample_size"],
                            record["offline_dataset_seed"], record["optimizer_seed"])
                if identity in identities:
                    raise ValueError(f"Duplicate QI baseline run: {identity}.")
                identities.add(identity)
                rows.append({
                    "method": method, "problem": record["problem"],
                    "training_size": record["sample_size"], "offline_seed": record["offline_dataset_seed"],
                    "opt_seed": record["optimizer_seed"], "run_id": record["run_id"],
                    "status": "success" if success else "failed",
                    "dataset_source": record.get("sampling_strategy", ""),
                    "protocol_version": record.get("algorithm_protocol", ""),
                    "configured_n_gen": record.get("n_gen", ""),
                    "configured_pop_size": record.get("pop_size", ""),
                    "number_of_feasible_solutions": record["solution_count"],
                    "source_project": "qi_distortion", "qi_run_status": record["run_status"],
                    "qi_solution_file": str(solution) if solution else "",
                    "qi_solution_index_file": str(index) if index else "",
                    "qi_solution_block_id": record["solution_block_id"],
                })
    missing_methods = set(QI_BASELINES.values()) - {row["method"] for row in rows}
    if missing_methods:
        raise ValueError(f"QI archive is missing baseline records for {', '.join(sorted(missing_methods))}.")
    if table_signature != _input_signature(tables, directories):
        raise ValueError("A QI result table changed while it was being read.")
    signature = _input_signature([*tables, *sorted(archive_files)], directories)
    signature["archive_format"] = "qi_grouped_csv"
    return rows, archives, signature


class _CsvCheckpoint:
    """Append CSV batches and retain the byte boundary of the last committed batch."""

    def __init__(self, output, grouped, fields, signature):
        self.output = output
        self.grouped = grouped
        self.fields = fields
        self.directory = output if grouped else output.parent
        prefix = ".rescore" if grouped else f".{output.name}.rescore"
        self.lock = self.directory / f"{prefix}.lock"
        self.path = self.directory / f"{prefix}.checkpoint.json"
        self.temporary = self.directory / f"{prefix}.checkpoint.tmp"
        self.signature = {"version": 1, "fields": fields, **signature}

    def _save(self, state):
        with self.temporary.open("w", encoding="utf-8") as handle:
            json.dump(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        self.temporary.replace(self.path)
        self.state = state

    def load(self):
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
            if self.state["signature"] != self.signature:
                raise ValueError("Rescore inputs, evaluation settings, or output columns changed. Use a new output path.")
        else:
            experiment_dirs = {"primary_methods", "baselines", "summary", "standalone"}
            exists = (
                any(
                    path not in {self.lock, self.temporary}
                    and not (path.name in experiment_dirs and path.is_dir())
                    for path in self.directory.iterdir()
                )
                if self.grouped else self.output.exists()
            )
            if exists:
                raise ValueError(f"Output already exists without a rescore checkpoint: {self.output}")
            self._save({"signature": self.signature, "next_row": 0, "sizes": {}, "writing": []})

        sizes = self.state["sizes"]
        writing = set(self.state["writing"])
        for name in sizes.keys() | writing:
            if self.grouped and re.fullmatch(r"results_[a-z0-9_]+\.csv", name):
                continue
            if not self.grouped and name == self.output.name:
                continue
            raise ValueError(f"Unexpected output CSV in the checkpoint: {name}")

        for name, size in sizes.items():
            path = self.directory / name
            if not path.is_file():
                raise ValueError(f"Missing committed output CSV: {path}")
            actual_size = path.stat().st_size
            if actual_size < size or (actual_size != size and name not in writing):
                raise ValueError(f"Output CSV length disagrees with the checkpoint: {path}")
        for name in writing:
            path = self.directory / name
            if name in sizes:
                with path.open("r+b") as handle:
                    handle.truncate(sizes[name])
                    os.fsync(handle.fileno())
            else:
                path.unlink(missing_ok=True)
        for name in sizes:
            path = self.directory / name
            with path.open(newline="", encoding="utf-8") as handle:
                if next(csv.reader(handle), None) != self.fields:
                    raise ValueError(f"Output CSV header disagrees with the checkpoint: {path}")
        if writing:
            self._save(dict(self.state, writing=[]))

    def commit(self, rows, next_row):
        grouped_rows = defaultdict(list)
        skipped = self.state.get("skipped_candidate_rows", 0)
        for row in rows:
            if row is None:
                skipped += 1
                continue
            name = _output_filename(row["method"]) if self.grouped else self.output.name
            grouped_rows[name].append(row)
        if not self.grouped and not self.state["sizes"]:
            grouped_rows.setdefault(self.output.name, [])
        if not grouped_rows:
            if next_row != self.state["next_row"]:
                self._save(dict(self.state, next_row=next_row, skipped_candidate_rows=skipped))
            return

        sizes = self.state["sizes"].copy()
        for name in grouped_rows:
            if name not in sizes and (self.directory / name).exists():
                raise ValueError(f"Output CSV is outside the checkpoint: {self.directory / name}")
        # Record which files might have an incomplete suffix before writing them.
        self._save(dict(self.state, writing=list(grouped_rows)))
        for name, group in grouped_rows.items():
            path = self.directory / name
            with path.open("a" if name in sizes else "x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, self.fields, extrasaction="ignore")
                if name not in sizes:
                    writer.writeheader()
                writer.writerows(group)
                handle.flush()
                os.fsync(handle.fileno())
                sizes[name] = os.fstat(handle.fileno()).st_size
        self._save(dict(
            self.state, next_row=next_row, sizes=sizes, writing=[], skipped_candidate_rows=skipped,
        ))


def _discover_inputs(directories):
    if directories:
        roots = [root / child for root in directories for child in ("", "primary_methods", "baselines")]
        return result_paths(roots)
    archive = PROJECT_ROOT / "results"
    experiments = PROJECT_ROOT / "experiments"
    output = PROJECT_ROOT / "output"
    primary = (
        result_paths(archive / "primary_methods")
        or result_paths(experiments / "results_primary_methods")
        or result_paths(output / "primary_methods")
    )
    baselines = (
        result_paths(archive / "baselines")
        or result_paths(experiments / "results_baselines")
        or result_paths(output / "baselines")
    )
    return primary + baselines


def _pending_npz_runs(rows, sources, committed):
    pending = []
    shared_paths = defaultdict(list)
    for start, end, roots in sources:
        for position in range(start, end):
            row = rows[position]
            if row["status"] == "success":
                path = _candidate_path(roots, row)
                identity = (
                    path, row["method"], row["problem"], row["training_size"],
                    row.get("offline_seed") or row.get("lhs_seed"), row["opt_seed"],
                )
                shared_paths[identity].append(row)
                if position >= committed:
                    pending.append((position, row, path, identity))
    return [
        (
            position, row, path,
            tuple(other for other in shared_paths[identity] if other is not row),
            None,
        )
        for position, row, path, identity in pending
    ]


def _run_export(export, rows, sources, max_workers, contexts, qi_archives=None):
    export.load()
    committed = export.state["next_row"]
    deduplicated = export.state.get("deduplicated_rows", 0)
    if not 0 <= committed <= len(rows):
        raise ValueError("Checkpoint row count is outside the input CSVs.")
    if qi_archives is None:
        pending = _pending_npz_runs(rows, sources, committed)
    else:
        pending = [
            (position, rows[position], path, (), source)
            for position, (path, source) in qi_archives.items() if position >= committed
        ]
    missing = sorted(path for path in {task[2] for task in pending} if not path.is_file())
    if missing:
        raise ValueError(f"Missing {len(missing)} candidate files, including {missing[0]}.")
    workers = min(max_workers, len(pending))
    print(
        f"Found {len(rows)} rows, {committed} already committed. "
        f"Rescoring {len(pending)} rows with {workers} worker(s).",
        flush=True,
    )
    mse_count = 0
    recomputed = 0
    for task, updates in zip(pending, _rescore_updates(pending, workers, contexts)):
        position, row, path, _, _ = task
        if updates is None:
            rows[position] = None
            print(f"Skipped input row {position + 1}: {path.name} matches another run record.", flush=True)
            continue
        row.update(updates)
        mse_count += int(np.isfinite(updates["MSEsur_real"]))
        recomputed += 1
        if recomputed % CHECKPOINT_INTERVAL == 0:
            export.commit(rows[committed:position + 1], position + 1)
            committed = position + 1
            saved = committed - export.state.get("skipped_candidate_rows", 0) - deduplicated
            print(f"Rescored {recomputed} rows. Saved {saved} CSV records.", flush=True)
    export.commit(rows[committed:], len(rows))
    skipped = export.state.get("skipped_candidate_rows", 0)
    print(
        f"Saved {len(rows) - skipped - deduplicated} rows in {len(export.state['sizes'])} CSV file(s). "
        f"Recomputed HVreal and IGDplus for {recomputed} rows and MSEsur_real for {mse_count} rows. "
        f"Skipped {skipped} historical rows whose shared candidate matched a different record.",
        flush=True,
    )


def _read_npz_sources(inputs, candidate_roots):
    signature = _input_signature(inputs, candidate_roots)
    fields = {}
    rows = []
    sources = []
    for input_csv in inputs:
        parent = input_csv.parent
        run_dir = parent.parent if parent.name in {"csv", "baseline_csv"} else parent
        roots = candidate_roots or [run_dir / "candidates"]
        start = len(rows)
        with input_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {
                "problem", "method", "status", "training_size", "opt_seed", "HVreal",
                "objective_min", "objective_max", "hv_reference_point_normalized", "number_of_feasible_solutions",
            }
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"Input is missing required result columns: {input_csv}")
            fields.update(dict.fromkeys(reader.fieldnames))
            rows.extend(reader)
        sources.append((start, len(rows), roots))
    if signature != _input_signature(inputs, candidate_roots):
        raise ValueError("An input CSV changed while it was being read.")
    return rows, sources, fields, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", metavar="PATH",
                        help="explicit input CSVs followed by the output path")
    parser.add_argument("--results-dir", type=Path, action="append",
                        help="find result CSVs here and export to project-root output/; repeat as needed")
    parser.add_argument("--grouped", action="store_true", help="write one CSV per primary family or baseline method")
    parser.add_argument("--candidates-dir", type=Path, action="append",
                        help="candidate root directory; repeat if files are stored in multiple roots")
    parser.add_argument("--qi-solutions-dir", type=Path, action="append",
                        help="QI opt_solutions/main_experiment or dataset_size_sensitivity; repeat to include both")
    parser.add_argument("--output-dir", type=Path, help="grouped output directory for QI mode")
    parser.add_argument("--max-workers", type=int, default=1,
                        help="maximum number of processes for rescoring candidates (default: 1)")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1.")

    qi_archives = None
    try:
        if args.qi_solutions_dir:
            if args.paths or args.results_dir or args.candidates_dir:
                parser.error("Use --qi-solutions-dir separately from NPZ inputs.")
            rows, qi_archives, signature = _read_qi_sources(args.qi_solutions_dir)
            output = args.output_dir or PROJECT_ROOT / "output" / "rescore_qi_baselines"
            sources, fields, grouped_output = [], dict.fromkeys(rows[0]), True
        else:
            if args.output_dir:
                parser.error("Use --output-dir with --qi-solutions-dir.")
            if args.paths:
                if len(args.paths) < 2 or args.results_dir:
                    parser.error("Supply input CSVs followed by the output path, or use --results-dir.")
                inputs, output = args.paths[:-1], args.paths[-1]
                grouped_output = args.grouped
            else:
                inputs = _discover_inputs(args.results_dir)
                output = PROJECT_ROOT / "output"
                grouped_output = True
            if not inputs:
                parser.error("No result CSV files found. Specify --results-dir or list input CSV files.")
            rows, sources, fields, signature = _read_npz_sources(inputs, args.candidates_dir or [])
    except (ValueError, OSError) as error:
        parser.error(str(error))

    for name in (
        "IGDplus", "MSEsur_real", "igdplus_reference_source", "objective_normalization_source",
        "HVreal", "hv_reference_point_normalized", "objective_min", "objective_max",
    ):
        fields.setdefault(name)
    fields = [name for name in fields if name not in LEGACY_SURROGATE_METRIC_FIELDS | {"MSEpre"}]
    problems = sorted({row["problem"] for row in rows if row["status"] == "success"})
    contexts = {}
    pool_hashes = {}
    if problems:
        print(f"Preparing full official training-pool metrics for {len(problems)} problems.", flush=True)
    try:
        for problem in problems:
            contexts[problem], pool_hashes[problem] = _official_metric_context(problem)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    signature["official_pool_hashes"] = pool_hashes
    signature["igd_sources"] = {problem: context[2] for problem, context in contexts.items()}
    signature["hv_references"] = {problem: context[0].ref_point.tolist() for problem, context in contexts.items()}

    export = _CsvCheckpoint(output.resolve(), grouped_output, fields, signature)
    export.directory.mkdir(parents=True, exist_ok=True)
    with export.lock.open("a") as lock:
        try:
            # Process-level locks are not inherited by forked rescore workers.
            fcntl.lockf(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another rescore process is writing to {output}.")
        try:
            _run_export(export, rows, sources, args.max_workers, contexts, qi_archives)
        except (ValueError, OSError, sqlite3.Error) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
