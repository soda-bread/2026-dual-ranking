import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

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
