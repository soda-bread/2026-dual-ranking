import csv
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

try:
    import fcntl
except ImportError:
    fcntl = None


# Columns of metrics that are no longer reported: surrogate-space HV and every
# IGD+ value.  They are dropped when an older result file is read or upgraded.
LEGACY_METRIC_FIELDS = {
    "HVsur", "HV_sur", "HV_sur_mean", "HV_sur_std",
    "IGDplus_sur", "IGD_plus_sur", "IGD_plus_sur_mean", "IGD_plus_sur_std",
    "IGDplus", "igdplus_reference_source",
    "IGD_plus_real", "IGD_plus_source", "IGD_plus_real_mean", "IGD_plus_real_std",
}


def candidate_archive_exists(output_dir, row):
    path = row.get("candidate_file")
    return bool(path) and (Path(output_dir) / path).is_file()


# Every runner writes one file per method: results/results_<name>.csv.
RESULT_DIRECTORY = "results"
D_BEST_RESULT_NAME = "d_best"
BASELINE_RESULT_NAMES = {
    "Prob-RVEA": "prob_rvea",
    "Prob-MOEA/D": "prob_moead",
    "TGPR-MO": "tgpr_mo",
    "DDMOEA-GAN": "ddmoea_gan",
    "End2End-Vallina": "end2end_vallina",
    "End2End-GradNorm": "end2end_gradnorm",
    "End2End-PcGrad": "end2end_pcgrad",
    "MultiHead-Vallina": "multihead_vallina",
    "MultiHead-GradNorm": "multihead_gradnorm",
    "MultiHead-PcGrad": "multihead_pcgrad",
    "MultipleModels-Vallina": "multiplemodels_vallina",
    "MultipleModels-COM": "multiplemodels_com",
    "MultipleModels-IOM": "multiplemodels_iom",
    "MultipleModels-RoMA": "multiplemodels_roma",
    "MultipleModels-ICT": "multiplemodels_ict",
    "MultipleModels-TriMentoring": "multiplemodels_trimentoring",
    "MOBO-Vallina": "mobo_vallina",
    "PCD": "pcd",
    "ParetoFlow": "paretoflow",
}


def result_directory(output_dir):
    return Path(output_dir) / RESULT_DIRECTORY


def result_path(output_dir, name):
    return result_directory(output_dir) / f"results_{name}.csv"


def run_directory(result_file):
    """The run folder of a result file; its rows name their candidate files from there."""
    parent = Path(result_file).parent
    return parent.parent if parent.name == RESULT_DIRECTORY else parent


def baseline_result_path(output_dir, method):
    return result_path(output_dir, BASELINE_RESULT_NAMES[method])


def append_csv_rows(path, fields, rows, *, keep_other_fields=False):
    """Append with the current schema, upgrading an older header if needed."""
    path = Path(path)
    fields = tuple(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f"{path.name}.lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        with path.open("a+", newline="", encoding="utf-8") as handle:
            handle.seek(0)
            reader = csv.DictReader(handle)
            old_fields = tuple(reader.fieldnames or ())
            if keep_other_fields:
                fields += tuple(
                    name for name in old_fields
                    if name not in fields
                    and name not in LEGACY_METRIC_FIELDS
                    and not name.endswith("_HV_sur")
                )
            if not old_fields or old_fields == fields:
                handle.seek(0, os.SEEK_END)
                writer = csv.DictWriter(handle, fields, extrasaction="ignore")
                if not old_fields:
                    writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
                return
            with NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False,
            ) as updated:
                temporary = Path(updated.name)
                try:
                    os.chmod(temporary, path.stat().st_mode & 0o777)
                    writer = csv.DictWriter(updated, fields, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(reader)
                    writer.writerows(rows)
                    updated.flush()
                    os.fsync(updated.fileno())
                    updated.close()
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.any(np.isfinite(values)):
        return np.nan, np.nan
    return float(np.nanmean(values)), float(np.nanstd(values))


def _summary_rows(method_name, optimizer_names, problem_names, all_results):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []
    for optimizer_name in optimizer_names:
        for problem_name in problem_names:
            results = all_results[problem_name][optimizer_name]
            mse_mean, mse_std = _mean_std(
                results.get("mse_test_list", results.get("sur_real_mse_list", []))
            )
            mse_sur_real_mean, mse_sur_real_std = _mean_std(
                results.get("mse_sur_real_list", results.get("sur_real_mse_list", []))
            )
            hv_real_mean, hv_real_std = _mean_std(results.get("hv_real_list", []))
            rows.append(
                {
                    "timestamp": timestamp,
                    "method": method_name,
                    "optimizer": optimizer_name,
                    "problem": problem_name,
                    "MSE_test_mean": mse_mean,
                    "MSE_test_std": mse_std,
                    "MSE_sur_real_mean": mse_sur_real_mean,
                    "MSE_sur_real_std": mse_sur_real_std,
                    "HV_real_mean": hv_real_mean,
                    "HV_real_std": hv_real_std,
                }
            )
    return rows


def _seed_detail_rows(method_name, optimizer_names, problem_names, all_results):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []
    for optimizer_name in optimizer_names:
        for problem_name in problem_names:
            results = all_results[problem_name][optimizer_name]
            for detail in results.get("run_details", []):
                rows.append(
                    {
                        "timestamp": timestamp,
                        "method": method_name,
                        "optimizer": optimizer_name,
                        "problem": problem_name,
                        "seed": detail.get("seed"),
                        "time": detail.get("time"),
                        "MSE_test": detail.get("mse_test", detail.get("offline_test_mse")),
                        "MSE_sur_real": detail.get(
                            "mse_sur_real",
                            detail.get("sur_real_mse"),
                        ),
                        "HV_real": detail.get("hv_real"),
                        "HV_bounds_check": detail.get("hv_bounds_check"),
                        "solution_count": (
                            detail.get("solution_count")
                            if detail.get("solution_count") is not None
                            else (
                                None
                                if detail.get("solution") is None
                                else int(np.asarray(detail.get("solution")).shape[0])
                            )
                        ),
                    }
                )
    return rows


def _fmt_value(value):
    if value is None:
        return "nan"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return "nan"
    if value == 0.0:
        return "0"
    return f"{value:.3e}"


def _raw_value(value):
    if value is None:
        return "None"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _format_result_table(table):
    table = table.copy()
    metadata_columns = {"timestamp", "method", "optimizer", "problem"}
    for column in table.columns:
        if column not in metadata_columns:
            table[column] = table[column].map(_fmt_value)
    return table


def _safe_filename(name):
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )


def append_seed_txt(method_name, optimizer_names, problem_names, all_results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{_safe_filename(method_name)}.txt"
    rows = _seed_detail_rows(
        method_name=method_name,
        optimizer_names=optimizer_names,
        problem_names=problem_names,
        all_results=all_results,
    )
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n# {datetime.now().astimezone().isoformat(timespec='seconds')} | {method_name}\n")
        if not rows:
            handle.write("No seed records.\n")
        for row in rows:
            handle.write(
                "method={method} | optimizer={optimizer} | problem={problem} | "
                "seed={seed} | time={time} | MSE_test={MSE_test} | "
                "MSE_sur_real={MSE_sur_real} | "
                "HV_real={HV_real} | HV_bounds_check={HV_bounds_check} | "
                "solution_count={solution_count}\n".format(
                    method=row["method"],
                    optimizer=row["optimizer"],
                    problem=row["problem"],
                    seed=row["seed"],
                    time=_raw_value(row["time"]),
                    MSE_test=_raw_value(row["MSE_test"]),
                    MSE_sur_real=_raw_value(row["MSE_sur_real"]),
                    HV_real=_raw_value(row["HV_real"]),
                    HV_bounds_check=row["HV_bounds_check"],
                    solution_count=row["solution_count"],
                )
            )
    print(f"Appended seed detail TXT to: {output_path}")
    return output_path


def append_single_seed_txt(method_name, optimizer_name, problem_name, detail, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{_safe_filename(method_name)}.txt"
    row = {
        "method": method_name,
        "optimizer": optimizer_name,
        "problem": problem_name,
        "seed": detail.get("seed"),
        "time": detail.get("time"),
        "MSE_test": detail.get("mse_test", detail.get("offline_test_mse")),
        "MSE_sur_real": detail.get("mse_sur_real", detail.get("sur_real_mse")),
        "HV_real": detail.get("hv_real"),
        "HV_bounds_check": detail.get("hv_bounds_check"),
        "solution_count": detail.get("solution_count"),
        "no_feasible_solution": detail.get("no_feasible_solution", False),
        "no_feasible_reason": detail.get("no_feasible_reason"),
    }
    line = (
        "{timestamp} | method={method} | optimizer={optimizer} | problem={problem} | "
        "seed={seed} | time={time} | MSE_test={MSE_test} | "
        "MSE_sur_real={MSE_sur_real} | "
        "HV_real={HV_real} | HV_bounds_check={HV_bounds_check} | "
        "solution_count={solution_count} | no_feasible_solution={no_feasible_solution} | "
        "no_feasible_reason={no_feasible_reason}\n"
    ).format(
        timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        method=row["method"],
        optimizer=row["optimizer"],
        problem=row["problem"],
        seed=row["seed"],
        time=_raw_value(row["time"]),
        MSE_test=_raw_value(row["MSE_test"]),
        MSE_sur_real=_raw_value(row["MSE_sur_real"]),
        HV_real=_raw_value(row["HV_real"]),
        HV_bounds_check=row["HV_bounds_check"],
        solution_count=row["solution_count"],
        no_feasible_solution=row["no_feasible_solution"],
        no_feasible_reason=row["no_feasible_reason"],
    )
    with output_path.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return output_path


def append_result_csv(
    method_name,
    optimizer_names,
    problem_names,
    all_results,
    result_csv_path,
    write_seed_txt=True,
):
    result_csv_path = Path(result_csv_path)
    table = pd.DataFrame(
        _summary_rows(
            method_name=method_name,
            optimizer_names=optimizer_names,
            problem_names=problem_names,
            all_results=all_results,
        )
    )
    formatted_table = _format_result_table(table)
    append_csv_rows(result_csv_path, formatted_table.columns, formatted_table.to_dict("records"))
    if write_seed_txt:
        append_seed_txt(
            method_name=method_name,
            optimizer_names=optimizer_names,
            problem_names=problem_names,
            all_results=all_results,
            output_dir=result_csv_path.parent,
        )
    print("Final summary")
    print(formatted_table.to_string(index=False))
    print(f"Appended final result CSV to: {result_csv_path}")
    return formatted_table
