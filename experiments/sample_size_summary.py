#!/usr/bin/env python3
"""Summarize experiment results with the statistics of Off-MOO-Bench.

Mean, Std and Rank are computed by the official ``process_results.py`` (see
``src/off_moo_statistics.py``).  A seed of the benchmark's tables is one run
here: one offline dataset seed with one optimization seed.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


# HV of a whole returned set, and of what is left after its best 25% and 50%
# are removed (the 100th, 75th and 50th percentile of Off-MOO-Bench).
HV_METRICS = ("HVreal", "HVreal_75th", "HVreal_50th")
METRICS = ("MSEpre", "MSEsur_real", *HV_METRICS)
RANK_SETTING_KEYS = ["dataset_source", "configured_n_gen", "configured_pop_size", "training_size"]
PROBLEM_KEYS = [*RANK_SETTING_KEYS[:-1], "problem", "method", "training_size"]
# One run.  The benchmark's tables call it a seed.
RUN_KEYS = ["lhs_seed", "opt_seed"]
STATISTICS_COLUMNS = [
    *PROBLEM_KEYS, "task_type", "protocol_version", "result_source",
    "metric", "runs", "mean", "std",
]
RANK_COLUMNS = [
    *RANK_SETTING_KEYS, "metric", "method", "task_type",
    "mean_rank", "std_rank", "seeds",
]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR.parent))


def current_hv_mask(frame):
    """Rows whose HV used the Off-MOO-Bench reference for their recorded bounds."""
    from src.metrics import hv_reference_is_current

    empty = pd.Series("", index=frame.index)
    columns = (
        frame.get(name, empty)
        for name in ("hv_reference_point_normalized", "objective_min", "objective_max")
    )
    return pd.Series(
        [
            hv_reference_is_current(problem, reference, lower, upper)
            for problem, reference, lower, upper in zip(frame["problem"], *columns)
        ],
        index=frame.index,
        dtype=bool,
    )


@lru_cache(maxsize=2)
def _default_method_settings(dataset_source):
    from experiments.sample_size_common import load_config_file

    filename = "config_official_pool.yaml" if dataset_source == "official_pool" else "config.yaml"
    return load_config_file(EXPERIMENTS_DIR / filename)


def _expected_protocol_version(method, dataset_source, problem, method_settings=None):
    """Return the repository's current protocol for a known method."""

    method = str(method)
    dataset_source = str(dataset_source)
    from experiments.method_registry import ALL_METHOD_SPECS, D_BEST_METHOD

    if method == D_BEST_METHOD:
        from experiments.d_best import PROTOCOL_VERSION

        return PROTOCOL_VERSION

    if method in ALL_METHOD_SPECS:
        from experiments.sample_size_common import current_protocol_version

        if method_settings is None:
            method_settings = _default_method_settings(dataset_source)
        return current_protocol_version(dataset_source, method, problem, method_settings=method_settings)

    from experiments.DL_MOBO_baseline import (
        BASELINE_NAMES as DL_BASELINES,
    )

    if method in DL_BASELINES:
        from experiments.DL_MOBO_baseline.core import current_protocol_version

        return current_protocol_version(method, problem)

    from experiments.generative_baseline import (
        BASELINE_NAMES as GENERATIVE_BASELINES,
    )

    if method in GENERATIVE_BASELINES:
        from experiments.generative_baseline.common import current_protocol_version

        return current_protocol_version(problem)
    return None


def result_paths(input_dirs, *, include_combined_baselines=True):
    from experiments.sample_size_common import raw_result_paths, result_directory

    if isinstance(input_dirs, (str, Path)):
        input_dirs = [Path(input_dirs)]
    paths = []
    for input_dir in (Path(value) for value in input_dirs):
        paths.extend(raw_result_paths(result_directory(input_dir), every_runner=True))
        paths.extend(sorted(input_dir.glob("exp*_results.csv")))
        paths.extend(sorted(input_dir.glob("results_*.csv")))
        if include_combined_baselines:
            for filename in ("uncertainty_aware_baselines.csv", "dl_baselines.csv", "generative_baselines.csv"):
                path = input_dir / filename
                if path.is_file():
                    paths.append(path)
    return list(dict.fromkeys(path.resolve() for path in paths))


def read_result_frame(path, method_settings=None):
    from experiments.result_recording import LEGACY_METRIC_FIELDS, run_directory
    from experiments.sample_size_common import load_run_method_settings

    frame = pd.read_csv(path).drop(columns=list(LEGACY_METRIC_FIELDS), errors="ignore")
    frame["result_source"] = path.name
    if "lhs_seed" not in frame.columns:
        frame["lhs_seed"] = frame.get("offline_seed")
    elif "offline_seed" in frame.columns:
        frame["lhs_seed"] = frame["lhs_seed"].fillna(frame["offline_seed"])
    if "configured_pop_size" not in frame.columns:
        frame["configured_pop_size"] = frame.get("configured_output_size", 100)
    if "configured_n_gen" not in frame.columns:
        # Generative methods use a different internal sampler, but participate
        # in the shared 100-solution/10,000-evaluation comparison protocol.
        frame["configured_n_gen"] = 100
    for column in ("configured_n_gen", "configured_pop_size"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(100)
    if "dataset_source" not in frame.columns:
        frame["dataset_source"] = "lhs"
    else:
        frame["dataset_source"] = frame["dataset_source"].fillna("lhs").astype(str).str.strip().str.lower()
        frame.loc[frame["dataset_source"] == "", "dataset_source"] = "lhs"
    if method_settings is None:
        method_settings = load_run_method_settings(
            run_directory(path), frame["method"].dropna().unique()
        )
    frame["expected_protocol_version"] = [
        _expected_protocol_version(method, source, problem, method_settings)
        for method, source, problem in zip(frame["method"], frame["dataset_source"], frame["problem"])
    ]
    return frame


def generation_curves(successful):
    """Recorded generation metrics, averaged per method, problem and training size.

    Primary runs record the metrics of generations 1, 10, 20, ... in one JSON
    column.  This is the long table for plots: one row per generation, with the
    optimizer mean inside each offline dataset averaged over the datasets.
    """
    from src.generation_history import HISTORY_COLUMN, history_from_json

    names = ("MSEsur_real", *HV_METRICS)
    keys = [*PROBLEM_KEYS, "lhs_seed"]
    columns = [*PROBLEM_KEYS, "generation", "offline_seeds", *names]
    if HISTORY_COLUMN not in successful.columns:
        return pd.DataFrame(columns=columns)
    records = []
    for row in successful[[*keys, HISTORY_COLUMN]].itertuples(index=False):
        history = history_from_json(row[-1])
        if history is None:
            continue
        for index, generation in enumerate(history["generation"]):
            records.append((
                *row[:-1], int(generation),
                *(history[name][index] if name in history else None for name in names),
            ))
    if not records:
        return pd.DataFrame(columns=columns)
    runs = pd.DataFrame.from_records(records, columns=[*keys, "generation", *names])
    runs[list(names)] = runs[list(names)].apply(pd.to_numeric, errors="coerce")
    per_dataset = runs.groupby([*keys, "generation"], as_index=False)[list(names)].mean()
    grouped = per_dataset.groupby([*PROBLEM_KEYS, "generation"])
    curves = grouped[list(names)].mean()
    curves.insert(0, "offline_seeds", grouped["lhs_seed"].nunique())
    return curves.reset_index()[columns]


def metric_statistics(successful, metrics):
    """Mean and Std of every metric over the runs of a method on a problem."""
    from src.off_moo_statistics import mean_std, task_type

    records = []
    for keys, group in successful.groupby(PROBLEM_KEYS):
        key = dict(zip(PROBLEM_KEYS, keys))
        for metric in metrics:
            values = group[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            # D(best) and PCD have no surrogate, so no MSEpre.
            if metric not in HV_METRICS and not len(values):
                continue
            mean, std = mean_std(values) if len(values) else (np.nan, np.nan)
            records.append({
                **key,
                "task_type": task_type(key["problem"]),
                "protocol_version": group["protocol_version"].iloc[-1],
                "result_source": group["result_source"].iloc[-1],
                "metric": metric, "runs": len(values), "mean": mean, "std": std,
            })
    return pd.DataFrame.from_records(records, columns=STATISTICS_COLUMNS)


def metric_average_ranks(successful, metrics):
    """Rank of every method: mean and Std over the runs of its average rank.

    The methods are ranked on each problem within one run.  The ranks are
    averaged over the problems of a task type and over all problems, and the
    mean and the standard deviation of these averages over the runs are
    reported.  The hypervolumes rank the larger value first and the errors the
    smaller one.
    """
    from src.off_moo_statistics import average_ranks, task_type

    frames = []
    for setting, group in successful.groupby(RANK_SETTING_KEYS):
        methods = sorted(group["method"].unique())
        problems = sorted(group["problem"].unique())
        task_types = {problem: task_type(problem) for problem in problems}
        for metric in metrics:
            valid = group.loc[np.isfinite(group[metric])]
            seed_tables = {
                seed: rows.pivot(index="method", columns="problem", values=metric)
                .reindex(index=methods, columns=problems)
                for seed, rows in valid.groupby(RUN_KEYS)
            }
            ranks = average_ranks(
                seed_tables, task_types, larger_is_better=metric in HV_METRICS
            )
            ranks = ranks.loc[ranks["seeds"] > 0].copy()
            ranks.insert(0, "metric", metric)
            for name, value in reversed(list(zip(RANK_SETTING_KEYS, setting))):
                ranks.insert(0, name, value)
            frames.append(ranks)
    if not frames:
        return pd.DataFrame(columns=RANK_COLUMNS)
    return pd.concat(frames, ignore_index=True)[RANK_COLUMNS]


def summarize(
    input_dir: Path | list[Path], output_dir: Path, *,
    write_plots=True, method_settings=None, diagnostics_only=False,
):
    paths = result_paths(input_dir)
    if not paths:
        raise FileNotFoundError(f"No experiment result CSV files under {input_dir}")
    raw = pd.concat((read_result_frame(path, method_settings) for path in paths), ignore_index=True)
    if "protocol_version" not in raw.columns:
        raw["protocol_version"] = "unversioned"
    else:
        raw["protocol_version"] = raw["protocol_version"].fillna("unversioned")
        raw.loc[
            raw["protocol_version"].astype(str).str.strip() == "",
            "protocol_version",
        ] = "unversioned"
    if "configuration_hash" not in raw.columns:
        raw["configuration_hash"] = ""
    else:
        raw["configuration_hash"] = raw["configuration_hash"].fillna("")

    protocol_inventory = (
        raw.assign(
            result_identity=raw["protocol_version"].astype(str)
            + raw["configuration_hash"].astype(str).map(
                lambda value: f"|cfg={value}" if value else ""
            )
        )
        .groupby(["dataset_source", "method", "expected_protocol_version"], as_index=False, dropna=False)
        .agg(
            protocol_versions=(
                "protocol_version",
                lambda values: " | ".join(sorted(set(map(str, values)))),
            ),
            result_identities=(
                "result_identity",
                lambda values: " | ".join(sorted(set(map(str, values)))),
            ),
            identity_count=("result_identity", "nunique"),
        )
    )
    mixed = protocol_inventory[protocol_inventory["identity_count"] > 1]
    if not mixed.empty:
        details = ", ".join(
            f"{row.method} ({row.result_identities})"
            for row in mixed.itertuples()
        )
        warnings.warn(
            "Multiple protocol/configuration identities were found; stale rows "
            f"will not be mixed silently: {details}",
            RuntimeWarning,
        )

    known_protocol = raw["expected_protocol_version"].notna()
    stale_protocol = known_protocol & (
        raw["protocol_version"].astype(str)
        != raw["expected_protocol_version"].astype(str)
    )
    stale = raw[stale_protocol].copy()
    raw = raw[~stale_protocol].copy()
    if not stale.empty:
        warnings.warn(
            f"Excluded {len(stale)} rows whose protocol_version is not current. "
            "See stale_protocol_rows.csv.",
            RuntimeWarning,
        )
    protocol_counts = raw.groupby(PROBLEM_KEYS)["protocol_version"].nunique()
    if protocol_counts.gt(1).any():
        raise ValueError("Multiple active protocols for one method and task. Summarize separately or pass --config.")
    # Result files are append-only. The last row is the active configuration
    # for a method/run key, so stale protocol/configuration rows are not mixed.
    latest = raw.drop_duplicates([*PROBLEM_KEYS, "lhs_seed", "opt_seed"], keep="last")
    successful = latest[latest["status"] == "success"].copy()
    failed = latest[latest["status"] != "success"].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_output_dir = output_dir / "csv"
    csv_output_dir.mkdir(parents=True, exist_ok=True)
    protocol_inventory.to_csv(csv_output_dir / "protocol_inventory.csv", index=False)
    stale.to_csv(csv_output_dir / "stale_protocol_rows.csv", index=False)
    failed.to_csv(csv_output_dir / "failed_runs.csv", index=False)
    if diagnostics_only:
        return
    metrics = tuple(metric for metric in METRICS if metric in successful.columns)
    for metric in metrics:
        successful[metric] = pd.to_numeric(successful[metric], errors="coerce")

    stale_hv = ~current_hv_mask(successful)
    if stale_hv.any():
        warnings.warn(
            f"Excluded {int(stale_hv.sum())} HV values without the Off-MOO-Bench reference point.",
            RuntimeWarning,
        )
        successful.loc[stale_hv, [name for name in HV_METRICS if name in metrics]] = np.nan

    curves = generation_curves(successful.loc[~stale_hv])
    if not curves.empty:
        curves.to_csv(csv_output_dir / "generation_curves.csv", index=False)

    problem_summary = metric_statistics(successful, metrics)
    average_ranks = metric_average_ranks(successful, metrics)
    problem_summary.to_csv(csv_output_dir / "mean_std.csv", index=False)
    average_ranks.to_csv(csv_output_dir / "average_rank.csv", index=False)

    if write_plots and not average_ranks.empty:
        import matplotlib

        # Some legacy TGPR-MO modules enable TeX rendering globally.  Summary
        # plots must remain batch-safe on compute nodes without a TeX install.
        matplotlib.use("Agg", force=True)
        matplotlib.rcParams["text.usetex"] = False
        import matplotlib.pyplot as plt

        from src.off_moo_statistics import ALL_TASKS

        overall = average_ranks.loc[average_ranks["task_type"] == ALL_TASKS]
        for (source, n_gen, pop_size, metric), source_metric in overall.groupby(
            [
                "dataset_source", "configured_n_gen", "configured_pop_size",
                "metric",
            ]
        ):
            figure, axis = plt.subplots(figsize=(10, 6))
            for method, group in source_metric.groupby("method"):
                group = group.sort_values("training_size")
                axis.plot(group["training_size"], group["mean_rank"], marker="o", label=method)
            axis.set_xscale("log")
            axis.set_xlabel("Training size")
            axis.set_ylabel("Average rank (lower is better)")
            axis.set_title(
                f"Average rank by training size: {source} | "
                f"G={n_gen} | P={pop_size} | {metric}"
            )
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
            figure.tight_layout()
            figure.savefig(
                output_dir
                / f"average_rank_{source}_G{n_gen}_P{pop_size}_{metric}.png",
                dpi=180,
            )
            plt.close(figure)
    return problem_summary, average_ranks, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        action="append",
        help="result directory (default: output/); repeat to merge several",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, help="method settings for older or exported result CSVs")
    args = parser.parse_args(argv)
    output_root = Path(__file__).resolve().parents[1] / "output"
    inputs = args.input_dir or [output_root]
    output = args.output_dir or output_root / "summary"
    method_settings = None
    if args.config is not None:
        from experiments.sample_size_common import load_config_file

        method_settings = load_config_file(args.config)
    problem, ranks, failed = summarize(inputs, output, method_settings=method_settings)
    print(f"Wrote {len(problem)} rows of Mean and Std (mean_std.csv), {len(ranks)} "
          f"rows of Rank (average_rank.csv), the protocol inventory, stale rows, "
          f"{len(failed)} failed runs and the generation curves of the runs that "
          f"recorded them to {output / 'csv'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
