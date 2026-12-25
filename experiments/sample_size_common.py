"""Shared machinery for the training-size sensitivity experiment.

The unit of work is one (problem, train size, LHS seed, method) group. A group
trains its surrogate once, evaluates all requested optimizer seeds, and then
releases the surrogate instead of persisting it to disk.
"""

from __future__ import annotations

import ast
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_PACKAGES = PROJECT_ROOT / "python_packages"
if PYTHON_PACKAGES.is_dir() and str(PYTHON_PACKAGES) not in sys.path:
    sys.path.insert(0, str(PYTHON_PACKAGES))

import numpy as np
try:
    import yaml
except ImportError:
    yaml = None

EXPERIMENTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.problem_specs import (
    DISCRETE_BENCHMARK_PROBLEMS,
    EXPERIMENT_PROBLEMS,
    problem_search_protocol,
)
from experiments.method_registry import (  # noqa: E402
    ALL_METHOD_SPECS as METHOD_REGISTRY,
    BASELINE_FAMILIES,
    MethodSpec,
)


PROBLEMS = EXPERIMENT_PROBLEMS
TRAIN_SIZES = (50, 100, 200, 400, 1000)
LHS_SEEDS = tuple(range(1, 11))
OPT_SEEDS = tuple(range(1, 11))
TEST_SIZE = 100
LHS_PROTOCOL_VERSION = "lhs_full_offline_native_quantile_v6"
OFFICIAL_PROTOCOL_VERSION = "official_pool_full_offline_native_quantile_v10"
PYMOO_MUTATION_PROTOCOL_VERSION = "pm_individual1_variable1overd_v1"
RANK_AND_CROWD_PROTOCOL_VERSION = "shared_rank_crowd_break_v2"
SMS_EMOA_SURVIVAL_PROTOCOL_VERSION = "sms_emoa_merged_pool_hv_v1"
EBU_DR_PROTOCOL_VERSION = "ebu_dr_three_regime_v2"
BNN_TRAINING_PROTOCOL_VERSION = "bnn_kfold_steps_v1"
BNN_OOF_PROTOCOL_VERSION = "bnn_oof_inner_validation_v1"
PRIMARY_RUN_PROTOCOL_VERSION = "primary_candidate_metrics_v1"
EBU_CATEGORIES = {"ebu_dr", "ebu_only", "ebu_only_sort"}
PRIMARY_CATEGORIES = {"normal", "dr"} | EBU_CATEGORIES
QR_MAX_OPTIMIZATION_WORKERS = 40


# Linux QR workers use ``fork`` after fitting AutoGluon so optimizer children
# inherit the already-loaded predictors through copy-on-write.  Only compact
# integer task descriptors cross the multiprocessing queue; sending predictors
# through a spawn queue would duplicate their large in-memory state.
_QR_FORK_STATE = None
_QR_FIT_GATE = None
_QR_CPU_BUDGET = None
_QR_PIPELINE_FIT_CPUS = 1


def configure_qr_cpu_budget(fit_gate, available_cpus, cpu_changed, fit_cpus):
    """Share a CPU budget between concurrently resident QR groups."""
    global _QR_FIT_GATE, _QR_CPU_BUDGET, _QR_PIPELINE_FIT_CPUS
    _QR_FIT_GATE = fit_gate
    _QR_CPU_BUDGET = available_cpus, cpu_changed
    _QR_PIPELINE_FIT_CPUS = fit_cpus


@contextmanager
def _reserve_qr_cpus(requested, *, require_all=False):
    if _QR_CPU_BUDGET is None:
        yield requested
        return
    available, changed = _QR_CPU_BUDGET
    with changed:
        minimum = requested if require_all else 1
        changed.wait_for(lambda: available.value >= minimum)
        assigned = min(requested, available.value)
        available.value -= assigned
    try:
        yield assigned
    finally:
        with changed:
            available.value += assigned
            changed.notify_all()


def _dr_quantile(settings):
    return float(settings.get("dr_quantile", settings.get("dual_ranking_quantile", 0.90)))


def current_protocol_version(dataset_source, method=None, problem=None, *, method_settings=None):
    settings = _root_config if method_settings is None else method_settings
    version = (
        OFFICIAL_PROTOCOL_VERSION
        if str(dataset_source).strip().lower() == "official_pool"
        else LHS_PROTOCOL_VERSION
    )
    discrete_revision = 1
    if method is not None:
        spec = METHOD_REGISTRY.get(str(method))
        if spec is not None and spec.family in BASELINE_FAMILIES:
            discrete_revision = 2
        if spec is not None and (
            spec.family not in BASELINE_FAMILIES or spec.family == "ddmoea_gan"
        ):
            version = f"{version}+{PYMOO_MUTATION_PROTOCOL_VERSION}"
        if spec is not None and spec.category in PRIMARY_CATEGORIES | {"hidden"}:
            if spec.optimizer_name == "NSGA-II":
                survival_version = RANK_AND_CROWD_PROTOCOL_VERSION
            elif spec.optimizer_name == "SMS-EMOA":
                survival_version = SMS_EMOA_SURVIVAL_PROTOCOL_VERSION
            else:
                survival_version = "other_moea_survival_v1"
            version = f"{version}+{survival_version}"
        if spec is not None and spec.category in PRIMARY_CATEGORIES:
            version = f"{version}+{PRIMARY_RUN_PROTOCOL_VERSION}"
        if spec is not None and spec.category == "dr":
            quantile = _dr_quantile(settings)
            # The unqualified legacy protocol used the default 0.90 quantile.
            if quantile != 0.90:
                version = f"{version}+drq-{quantile!r}"
        if spec is not None and spec.category in EBU_CATEGORIES:
            method_configuration = dict(settings.get("ebu_dr") or {})
            configuration_hash = hashlib.sha256(
                json.dumps(method_configuration, sort_keys=True).encode("utf-8")
            ).hexdigest()
            version = (
                f"{version}+{EBU_DR_PROTOCOL_VERSION}"
                f"+cfg-{configuration_hash[:12]}"
            )
            if spec.category == "ebu_only":
                version = f"{version}+ebu_only_single_view_v1"
            elif spec.category == "ebu_only_sort":
                version = f"{version}+ebu_only_sort_v1"
        if spec is not None and spec.family == "bnn":
            bnn_configuration = dict(settings.get("bnn") or {})
            configuration_hash = hashlib.sha256(
                json.dumps(bnn_configuration, sort_keys=True).encode("utf-8")
            ).hexdigest()
            version = (
                f"{version}+{BNN_TRAINING_PROTOCOL_VERSION}"
                f"+cfg-{configuration_hash[:12]}"
            )
            if spec.category in EBU_CATEGORIES:
                version = f"{version}+{BNN_OOF_PROTOCOL_VERSION}"
        if spec is not None and spec.family == "ddmoea_gan":
            method_configuration = dict(settings.get("ddmoea_gan") or {})
            configuration_hash = hashlib.sha256(
                json.dumps(method_configuration, sort_keys=True).encode("utf-8")
            ).hexdigest()
            version = f"{version}+cfg-{configuration_hash[:12]}"
    return problem_search_protocol(version, problem, discrete_revision=discrete_revision)


def result_protocol_version(row):
    value = str(row.get("protocol_version") or "").strip()
    if value:
        return value
    source = str(row.get("dataset_source") or "lhs").strip().lower()
    # Unversioned results predate the current fixed-quantile uncertainty protocol
    # and must not be resumed under it.
    return f"{source}_unversioned"


def result_optimizer_settings(row):
    """Read versioned optimizer settings, defaulting legacy rows to 100/100."""

    return (
        int(row.get("configured_n_gen") or 100),
        int(row.get("configured_pop_size") or 100),
    )

def _scalar(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def load_config_file(path):
    if yaml is not None:
        with Path(path).open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    root, stack = {}, [(-1, {})]
    stack[0] = (-1, root)
    for index, raw in enumerate(lines):
        clean = raw.split("#", 1)[0].rstrip()
        if not clean.strip():
            continue
        indent, text = len(clean) - len(clean.lstrip()), clean.strip()
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if text.startswith("- "):
            parent.append(_scalar(text[2:].strip()))
            continue
        key, value = (part.strip() for part in text.split(":", 1))
        if value:
            parent[key] = _scalar(value)
            continue
        next_text = ""
        for following in lines[index + 1:]:
            following = following.split("#", 1)[0].strip()
            if following:
                next_text = following
                break
        child = [] if next_text.startswith("- ") else {}
        parent[key] = child
        stack.append((indent, child))
    return root


_root_config = load_config_file(EXPERIMENTS_DIR / "config.yaml")
_ablation_config = _root_config.get("sample_size_ablation", {})
TRAIN_SIZES = tuple(int(value) for value in _ablation_config.get("train_sizes", TRAIN_SIZES))
LHS_SEEDS = tuple(int(value) for value in _ablation_config.get("lhs_seeds", LHS_SEEDS))
OPT_SEEDS = tuple(int(value) for value in _ablation_config.get("opt_seeds", OPT_SEEDS))
TEST_SIZE = int(_ablation_config.get("test_size", TEST_SIZE))
DR_QUANTILE = _dr_quantile(_root_config)
EBU_DR_CONFIG = dict(_root_config.get("ebu_dr") or {})
BNN_CONFIG = dict(_root_config.get("bnn") or {})


def configure_method_settings(root_config):
    """Use method settings from the configuration selected by the runner.

    The module defaults remain useful for direct imports and tests, while the
    unified runner calls this function before it builds resume keys or jobs.
    """

    global _root_config, DR_QUANTILE, EBU_DR_CONFIG, BNN_CONFIG
    _root_config = dict(root_config or {})
    DR_QUANTILE = _dr_quantile(_root_config)
    EBU_DR_CONFIG = dict(_root_config.get("ebu_dr") or {})
    BNN_CONFIG = dict(_root_config.get("bnn") or {})
    view = str(EBU_DR_CONFIG.get("view", "concat"))
    uninformative = str(EBU_DR_CONFIG.get("uninformative", "sigma"))
    if view != "concat":
        raise ValueError("ebu_dr.view must be 'concat'.")
    if uninformative != "sigma":
        raise ValueError("ebu_dr.uninformative must be 'sigma'.")
    _validated_bnn_config()


def _validated_bnn_config():
    """Return the deterministic K-fold BNN step-selection configuration."""

    config = {
        "max_steps": 50000,
        "cv_folds": 5,
        "validation_interval": 100,
        "validation_patience": 20,
        "min_validation_steps": 2000,
        "validation_samples": 32,
        "final_step_rule": "median",
    }
    config.update(BNN_CONFIG)
    integer_fields = (
        "max_steps",
        "cv_folds",
        "validation_interval",
        "validation_patience",
        "min_validation_steps",
        "validation_samples",
    )
    for name in integer_fields:
        config[name] = int(config[name])
        if config[name] < 1:
            raise ValueError(f"bnn.{name} must be positive.")
    if config["cv_folds"] < 2:
        raise ValueError("bnn.cv_folds must be at least 2.")
    if config["min_validation_steps"] > config["max_steps"]:
        raise ValueError(
            "bnn.min_validation_steps cannot exceed bnn.max_steps."
        )
    config["final_step_rule"] = str(config["final_step_rule"]).strip().lower()
    if config["final_step_rule"] != "median":
        raise ValueError("bnn.final_step_rule must be 'median'.")
    return config


def _qr_fit_cpus():
    value = int(
        (_root_config.get("sample_size_ablation") or {}).get(
            "qr_fit_cpus", 1
        )
    )
    if value < 1:
        raise ValueError("sample_size_ablation.qr_fit_cpus must be positive.")
    return value


RESULT_FIELDS = (
    "problem", "method", "dataset_source", "protocol_version",
    "configured_n_gen", "configured_pop_size", "training_size",
    "offline_sample_size", "fit_size", "test_size", "offline_seed", "lhs_seed",
    "model_seed", "opt_seed", "subset_indices_hash", "run_id", "MSEpre",
    "MSEsur_real", "HVreal", "HVreal_75th", "HVreal_50th",
    "surrogate_normalization_source", "objective_normalization_source",
    "objective_min", "objective_max", "hv_reference_point_normalized",
    "final_output_target", "submitted_solution_count",
    "number_of_feasible_solutions",
    "optimizer_generation_count", "surrogate_evaluation_count",
    "runtime_surrogate_training", "runtime_optimization", "status",
    "bnn_selected_steps", "bnn_cv_fold_best_steps",
    "bnn_cv_fold_best_losses", "error_message", "surrogate_fit_id", "candidate_file",
    # JSON with the metrics of generations 1, 10, 20, ... of a primary run.
    "generation_metrics",
)
PRIMARY_RESULT_FIELDS = tuple(field for field in RESULT_FIELDS if field != "MSEpre")


def set_global_seed(seed: int) -> None:
    """Seed every installed RNG used by the experiment, without requiring it."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        import pyro
        pyro.set_rng_seed(seed)
    except ImportError:
        pass


def _stable_problem_seed(problem: str, offset: int) -> int:
    digest = hashlib.sha256(problem.encode("utf-8")).digest()
    return offset + int.from_bytes(digest[:4], "little") % 100_000


def _rows_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    if not len(a) or not len(b):
        return False
    return bool({row.tobytes() for row in np.ascontiguousarray(a)} &
                {row.tobytes() for row in np.ascontiguousarray(b)})


def dataset_path(output_dir: Path, problem: str, training_size: int, lhs_seed: int) -> Path:
    safe_problem = problem.upper().replace("-", "_")
    filename = f"{safe_problem}_train_test_N{training_size}_lhs{lhs_seed}.npz"
    output_dir = Path(output_dir)
    return output_dir / "npz" / filename


def load_or_create_dataset(
    output_dir: Path,
    problem_name: str,
    training_size: int,
    lhs_seed: int,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
) -> dict[str, np.ndarray]:
    """Load one shared dataset without changing the legacy LHS default."""

    dataset_source = str(dataset_source).strip().lower()
    if dataset_source == "official_pool":
        from src.official_pool import load_official_subset

        if subset_cache_root is None:
            subset_cache_root = Path(output_dir).parent / "data_subsets"
        return load_official_subset(
            cache_root=subset_cache_root,
            problem_name=problem_name,
            sample_size=training_size,
            offline_seed=lhs_seed,
            all_sample_sizes=all_sample_sizes or (training_size,),
        )
    if dataset_source != "lhs":
        raise ValueError(
            "dataset_source must be either 'lhs' or 'official_pool'."
        )

    # Legacy LHS mode below is intentionally unchanged.
    from pymoo.operators.sampling.lhs import LHS
    from src.offline_moo_adapter import repair_offline_moo_decisions
    from src.opt_problem import build_problem

    path = dataset_path(output_dir, problem_name, training_size, lhs_seed)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        arrays.setdefault("offline_seed", np.asarray(lhs_seed))
        arrays.setdefault("model_seed", np.asarray(lhs_seed))
        arrays.setdefault("offline_sample_size", np.asarray(training_size))
        arrays.setdefault("fit_size", np.asarray(len(arrays["X_train"])))
        arrays.setdefault("test_size", np.asarray(len(arrays["X_test"])))
        arrays.setdefault("dataset_source", np.asarray("lhs"))
        return arrays

    problem = build_problem(problem_name=problem_name)
    sampler = LHS()
    set_global_seed(lhs_seed)
    x_train = sampler(problem, int(training_size), seed=int(lhs_seed)).get("X")
    test_seed = _stable_problem_seed(problem_name, 400_000)
    x_test = sampler(problem, TEST_SIZE, seed=test_seed).get("X")
    x_train = np.asarray(repair_offline_moo_decisions(problem, x_train), dtype=float)
    x_test = np.asarray(repair_offline_moo_decisions(problem, x_test), dtype=float)
    if _rows_overlap(x_train, x_test):
        raise RuntimeError("Generated train/test datasets overlap")
    arrays = {
        "X_train": x_train,
        "y_train": np.asarray(problem.evaluate(x_train, return_values_of=["F"]), dtype=float),
        "X_test": x_test,
        "y_test": np.asarray(problem.evaluate(x_test, return_values_of=["F"]), dtype=float),
        "lhs_seed": np.asarray(lhs_seed),
        "test_seed": np.asarray(test_seed),
        "offline_seed": np.asarray(lhs_seed),
        "model_seed": np.asarray(lhs_seed),
        "offline_sample_size": np.asarray(training_size),
        "fit_size": np.asarray(len(x_train)),
        "test_size": np.asarray(len(x_test)),
        "dataset_source": np.asarray("lhs"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return arrays


def _fit_bnn_validation_probe(config, seed, x_train, y_train, x_val, y_val):
    from src.models import BNNRegressor

    model = BNNRegressor(max_steps=config["max_steps"], random_state=seed)
    return model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        validation_interval=config["validation_interval"],
        validation_patience=config["validation_patience"],
        min_validation_steps=config["min_validation_steps"],
        validation_samples=config["validation_samples"],
    )


def _select_bnn_training_steps(data, model_seed):
    """Select one full-data BNN training budget per objective with K-fold CV."""

    config = _validated_bnn_config()
    x = np.asarray(data["X_train"], dtype=float)
    y = np.asarray(data["y_train"], dtype=float)
    n_folds = min(config["cv_folds"], len(x))
    if n_folds < 2:
        raise ValueError("BNN step selection requires at least two rows.")
    permutation = np.random.default_rng(int(model_seed)).permutation(len(x))
    folds = np.array_split(permutation, n_folds)
    all_indices = np.arange(len(x))
    fold_best_steps = np.empty((n_folds, y.shape[1]), dtype=int)
    fold_best_losses = np.empty((n_folds, y.shape[1]), dtype=float)

    for fold_index, validation_indices in enumerate(folds):
        training_indices = np.setdiff1d(
            all_indices, validation_indices, assume_unique=True
        )
        for objective_index in range(y.shape[1]):
            fold_seed = (
                int(model_seed) + 1009 * fold_index + 9176 * objective_index
            )
            model = _fit_bnn_validation_probe(
                config,
                fold_seed,
                x[training_indices],
                y[training_indices, objective_index],
                x[validation_indices],
                y[validation_indices, objective_index],
            )
            fold_best_steps[fold_index, objective_index] = int(
                model.best_validation_step
            )
            fold_best_losses[fold_index, objective_index] = float(
                model.best_validation_loss
            )

    selected_steps = np.median(fold_best_steps, axis=0).astype(int)
    selected_steps = np.clip(selected_steps, 1, config["max_steps"])
    return {
        "selected_steps": selected_steps,
        "fold_best_steps": fold_best_steps,
        "fold_best_losses": fold_best_losses,
        "n_folds": n_folds,
    }


def _predictor_models(
    spec: MethodSpec,
    data: dict[str, np.ndarray],
    model_seed: int,
    *,
    bnn_steps=None,
):
    from src import models

    x, y = data["X_train"], data["y_train"]
    n_obj = y.shape[1]
    if spec.family == "gpr_rbf":
        pair = tuple(models.GPR_RBF() for _ in range(n_obj))
        for objective_index, model in enumerate(pair):
            model.fit(x, y[:, objective_index])
        return pair, "GPR_uncertainty"
    if spec.family == "gpr_matern":
        pair = tuple(models.GPR_Matern() for _ in range(n_obj))
        for objective_index, model in enumerate(pair):
            model.fit(x, y[:, objective_index])
        return pair, "GPR_uncertainty"
    if spec.family == "qr":
        model_paths = []
        try:
            for objective_index in range(n_obj):
                model_paths.append(models.autogluon_qr_fit_path(
                    x,
                    y[:, objective_index],
                    random_state=model_seed,
                    num_cpus=_qr_fit_cpus(),
                ))
            pair = tuple(
                models.autogluon_qr_load_path(path) for path in model_paths
            )
        except BaseException:
            for path in model_paths:
                shutil.rmtree(path, ignore_errors=True)
            raise
        return pair, "QR_uncertainty"
    if spec.family == "bnn":
        if bnn_steps is None:
            bnn_steps = np.full(
                n_obj, _validated_bnn_config()["max_steps"], dtype=int
            )
        bnn_steps = np.asarray(bnn_steps, dtype=int).reshape(-1)
        if len(bnn_steps) != n_obj or np.any(bnn_steps < 1):
            raise ValueError("bnn_steps must contain one positive value per objective.")
        pair = tuple(
            models.BNNRegressor(
                max_steps=int(bnn_steps[objective_index]),
                random_state=model_seed,
            )
            for objective_index in range(n_obj)
        )
        for objective_index, model in enumerate(pair):
            model.fit(x, y[:, objective_index])
        return pair, "BNN_uncertainty"
    if spec.family in {"xgboost", "ensemble"}:
        hyperparameters = {"XGB": {}} if spec.family == "xgboost" else None
        fit_kwargs = {"fit_weighted_ensemble": False} if spec.family == "xgboost" else {}
        pair = tuple(models.autogluon_fit_predict(
            x, y[:, i], data["X_test"], hyperparameters=hyperparameters,
            fit_kwargs=fit_kwargs, random_state=model_seed)[1] for i in range(n_obj))
        return pair, "Autogluon"
    if spec.family == "tabpfn":
        pair = tuple(
            models.tabpfn_fit_predict(
                x,
                y[:, i],
                data["X_test"],
                random_state=model_seed,
            )[1]
            for i in range(n_obj)
        )
        return pair, "TabPFN"
    raise ValueError(f"Not a predictor surrogate: {spec.family}")


def _train_predictor(lhs_seed: int, spec: MethodSpec, data, *, bnn_steps=None):
    """Train one method-local surrogate; no model is persisted to disk."""
    model_seed = int(lhs_seed)
    start = time.perf_counter()
    set_global_seed(model_seed)
    models_pair, use_surrogate = _predictor_models(
        spec, data, model_seed, bnn_steps=bnn_steps
    )
    elapsed = time.perf_counter() - start
    return models_pair, use_surrogate, elapsed, model_seed


class _OOFQRModel:
    """Small adapter giving AutoGluon QR the shared fit/predict protocol."""

    def __init__(self, random_state):
        self.random_state = int(random_state)
        self.model = None

    def fit(self, X, y):
        from src import models

        self.model = models.autogluon_qr_fit_predict(
            X,
            y,
            random_state=self.random_state,
            num_cpus=_qr_fit_cpus(),
        )[1]
        return self

    def predict(self, X):
        from src.models import autogluon_qr_mean_std

        return autogluon_qr_mean_std(self.model, X)

    def cleanup(self):
        finalizer = getattr(self.model, "_experiment_cleanup_finalizer", None)
        if finalizer is not None and finalizer.alive:
            finalizer()


class _OOFBNNModel:
    """Tune the BNN using only the training partition of the outer fold."""

    def __init__(self, random_state):
        self.random_state = int(random_state)

    def fit(self, X, y):
        from src.models import BNNRegressor

        config = _validated_bnn_config()
        selected_steps = config["max_steps"]
        if len(X) >= 2:
            order = np.random.default_rng(self.random_state).permutation(len(X))
            validation_size = max(1, len(X) // config["cv_folds"])
            validation = order[:validation_size]
            training = order[validation_size:]
            probe = _fit_bnn_validation_probe(
                config, self.random_state,
                X[training], y[training], X[validation], y[validation],
            )
            selected_steps = int(probe.best_validation_step)
            del probe
        self.model = BNNRegressor(max_steps=selected_steps, random_state=self.random_state)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


def _oof_model_factory(spec):
    def factory(objective_index, fold_index, fold_seed):
        del objective_index, fold_index
        from src import models

        if spec.family == "gpr_rbf":
            return models.GPR_RBF()
        if spec.family == "gpr_matern":
            return models.GPR_Matern()
        if spec.family == "bnn":
            return _OOFBNNModel(random_state=fold_seed)
        if spec.family == "qr":
            return _OOFQRModel(random_state=fold_seed)
        raise ValueError(f"EBU-DR does not support family: {spec.family}")

    return factory


def _ebu_configuration_hash(spec, data):
    training_digest = hashlib.sha256()
    for name in ("X_train", "y_train"):
        values = np.ascontiguousarray(data[name], dtype="<f8")
        training_digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        training_digest.update(values.tobytes())
    configuration = {"ebu_dr": EBU_DR_CONFIG, "training_sha256": training_digest.hexdigest()}
    if spec.family == "bnn":
        import torch

        configuration.update(
            bnn=_validated_bnn_config(),
            bnn_oof_protocol=BNN_OOF_PROTOCOL_VERSION,
            bnn_device="cuda" if torch.cuda.is_available() else "cpu",
        )
    return hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _ebu_cache_metadata(spec, data, problem_name, training_size, offline_seed):
    return {
        "protocol": EBU_DR_PROTOCOL_VERSION,
        "configuration_hash": _ebu_configuration_hash(spec, data),
        "dataset_source": str(_dataset_scalar(data, "dataset_source", "lhs")),
        "subset_indices_hash": _subset_indices_hash(data),
        "problem": str(problem_name),
        "family": str(spec.family),
        "training_size": int(training_size),
        "offline_seed": int(offline_seed),
        "n_folds": int(EBU_DR_CONFIG.get("n_folds", 5)),
    }


def _ebu_cache_path(output_dir, metadata):
    safe_problem = str(metadata["problem"]).replace("/", "_")
    safe_source = str(metadata["dataset_source"]).replace("/", "_")
    subset_tag = str(metadata["subset_indices_hash"] or "no-subset-hash")[:12]
    configuration_tag = str(metadata["configuration_hash"])[:12]
    filename = (
        f"{safe_problem}_{metadata['family']}_{safe_source}_"
        f"N{metadata['training_size']}_offline{metadata['offline_seed']}_"
        f"subset-{subset_tag}_cfg-{configuration_tag}.json"
    )
    return Path(output_dir) / "ebu_dr_cache" / filename


def _json_ebu_params(params):
    return {
        name: np.asarray(values).tolist()
        for name, values in params.items()
    }


def _write_ebu_params_table(output_dir, metadata, params):
    path = Path(output_dir) / "ebu_dr_params.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "protocol", "configuration_hash", "dataset_source",
        "subset_indices_hash", "problem", "family", "training_size",
        "offline_seed", "n_folds", "objective", "m", "tau2", "c",
        "slope", "s2max", "signal",
    )
    with path.open("a+", newline="", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            reader = csv.DictReader(handle)
            rows = list(reader)
            existing = {
                (
                    row.get("configuration_hash"),
                    row.get("dataset_source"),
                    row.get("subset_indices_hash"),
                    row.get("problem"),
                    row.get("family"),
                    int(row.get("training_size") or -1),
                    int(row.get("offline_seed") or -1),
                    int(row.get("objective") or -1),
                )
                for row in rows
            }
            handle.seek(0, os.SEEK_END)
            writer = csv.DictWriter(handle, fieldnames=fields)
            if handle.tell() == 0:
                writer.writeheader()
            for objective in range(len(params["m"])):
                key = (
                    metadata["configuration_hash"],
                    metadata["dataset_source"],
                    metadata["subset_indices_hash"],
                    metadata["problem"],
                    metadata["family"],
                    metadata["training_size"],
                    metadata["offline_seed"],
                    objective,
                )
                if key in existing:
                    continue
                row = {name: metadata.get(name, "") for name in fields}
                row.update({
                    "objective": objective,
                    "m": float(params["m"][objective]),
                    "tau2": float(params["tau2"][objective]),
                    "c": float(params["c"][objective]),
                    "slope": float(params["slope"][objective]),
                    "s2max": float(params["s2max"][objective]),
                    "signal": bool(params["signal"][objective]),
                })
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _cached_ebu_survival(
    output_dir,
    spec,
    data,
    problem_name,
    training_size,
    offline_seed,
    *,
    record_oof=False,
):
    from src.experiment import make_survival

    metadata = _ebu_cache_metadata(
        spec, data, problem_name, training_size, offline_seed
    )
    cache_path = _ebu_cache_path(output_dir, metadata)
    oof_path = cache_path.with_suffix(".oof.npz")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    started = time.perf_counter()
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            cached = None
            calibration_seconds = None
            oof_hash = None
            if cache_path.is_file():
                try:
                    payload = json.loads(cache_path.read_text(encoding="utf-8"))
                    if payload.get("metadata") == metadata:
                        cached = payload.get("params")
                        calibration_seconds = payload.get("calibration_seconds")
                        oof_hash = payload.get("oof_sha256")
                except (OSError, ValueError, TypeError):
                    cached = None
            oof_reusable = (
                record_oof and calibration_seconds is not None
                and oof_path.is_file()
                and hashlib.sha256(oof_path.read_bytes()).hexdigest() == oof_hash
            )
            if cached is None or (record_oof and not oof_reusable):
                oof_workers = 1
                if spec.family == "qr":
                    # AutoGluon fits with tiny training folds run in-process.
                    if len(data["X_train"]) >= 20:
                        run_config = _root_config.get("sample_size_ablation") or {}
                        oof_workers = int(run_config.get("qr_oof_workers", 1))
                    print(f"[qr-phase] fitting EBU fold models | workers={oof_workers}", flush=True)
                oof = {}

                def capture_oof(mean, std, folds):
                    oof.update(oof_mean=mean, oof_std=std, fold_ids=folds)

                calibration_started = time.perf_counter()
                survival = make_survival(
                    spec.category,
                    _oof_model_factory(spec),
                    data["X_train"],
                    data["y_train"],
                    seed=int(offline_seed),
                    n_folds=metadata["n_folds"],
                    tau2_rule=str(EBU_DR_CONFIG.get("tau2_rule", "floor")),
                    c_rule=str(EBU_DR_CONFIG.get("c_rule", "dispersion")),
                    oof_workers=oof_workers,
                    **({"oof_callback": capture_oof} if record_oof else {}),
                )
                calibration_seconds = time.perf_counter() - calibration_started
                if record_oof:
                    oof_temporary = oof_path.with_name(f".{oof_path.stem}.{os.getpid()}.npz")
                    np.savez_compressed(oof_temporary, y=data["y_train"], **oof)
                    os.replace(oof_temporary, oof_path)
                params = survival.eb_params
                payload = {
                    "metadata": metadata,
                    "params": _json_ebu_params(params),
                }
                if record_oof:
                    payload["calibration_seconds"] = calibration_seconds
                    payload["oof_sha256"] = hashlib.sha256(oof_path.read_bytes()).hexdigest()
                temporary = cache_path.with_name(
                    f"{cache_path.name}.tmp.{os.getpid()}"
                )
                temporary.write_text(
                    json.dumps(payload, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                os.replace(temporary, cache_path)
            else:
                params = {
                    name: np.asarray(values, dtype=(bool if name == "signal" else float))
                    for name, values in cached.items()
                }
                survival = make_survival(
                    spec.category,
                    _oof_model_factory(spec),
                    data["X_train"],
                    data["y_train"],
                    seed=int(offline_seed),
                    eb_params=params,
                )
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    _write_ebu_params_table(output_dir, metadata, survival.eb_params)
    if record_oof:
        survival.oof_archive = oof_path
        survival.calibration_seconds = calibration_seconds
    return survival, time.perf_counter() - started


def _survival(
    spec,
    models_pair,
    data,
    *,
    output_dir=None,
    problem_name=None,
    training_size=None,
    offline_seed=None,
    record_oof=False,
):
    from src.survival import Survival_dr, Survival_standard
    from src.uncertainty import gaussian_upper_scale

    if spec.category in {"normal", "hidden"}:
        return Survival_standard(), 0.0
    if spec.category in EBU_CATEGORIES:
        return _cached_ebu_survival(
            output_dir,
            spec,
            data,
            problem_name,
            training_size,
            offline_seed,
            **({"record_oof": True} if record_oof else {}),
        )
    if spec.category != "dr":
        raise ValueError(f"Unsupported primary method category: {spec.category}")

    if spec.family in {"gpr_rbf", "gpr_matern"}:
        return Survival_dr(
            alphas=[gaussian_upper_scale(DR_QUANTILE)] * len(models_pair),
        ), 0.0

    quantile = float(DR_QUANTILE)
    if quantile not in {0.8, 0.9, 0.95}:
        raise ValueError("DR quantile must be one of 0.8, 0.9, 0.95.")
    if spec.family not in {"qr", "bnn"}:
        raise ValueError(f"Unsupported DR family: {spec.family}")
    return Survival_dr(alpha=quantile), 0.0


def optimization_initial_population(x_train, population_size, optimization_seed):
    """Select a deterministic initial population controlled only by opt seed."""

    x_train = np.asarray(x_train, dtype=float)
    population_size = int(population_size)
    if x_train.ndim != 2 or len(x_train) == 0:
        raise ValueError("x_train must be a non-empty 2D array.")
    rng = np.random.default_rng(int(optimization_seed))
    if len(x_train) >= population_size:
        indices = rng.permutation(len(x_train))[:population_size]
    else:
        prefix = rng.permutation(len(x_train))
        indices = np.resize(prefix, population_size)
    return x_train[indices].copy()


def _dataset_scalar(data, name, default):
    value = data.get(name, default)
    return np.asarray(value).reshape(-1)[0]


def _hv_percentile_fields(detail):
    """The 75th and 50th percentile hypervolume columns of one run."""
    values = detail.get("hv_percentiles") or {}
    return {
        name: float(values.get(name, np.nan)) for name in ("HVreal_75th", "HVreal_50th")
    }


def _subset_indices_hash(data):
    indices = data.get("offline_indices")
    if indices is None:
        return ""
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    return hashlib.sha256(indices.tobytes()).hexdigest()


def _base_row(
    problem,
    method,
    training_size,
    lhs_seed,
    model_seed,
    opt_seed,
    training_time,
    data=None,
    dataset_source="lhs",
    n_gen=100,
    pop_size=100,
):
    data = {} if data is None else data
    dataset_source = str(_dataset_scalar(data, "dataset_source", dataset_source))
    protocol_version = current_protocol_version(dataset_source, method, problem)
    test_size = int(_dataset_scalar(data, "test_size", TEST_SIZE))
    fit_size = int(_dataset_scalar(data, "fit_size", training_size))
    offline_sample_size = int(
        _dataset_scalar(data, "offline_sample_size", training_size)
    )
    return {
        "problem": problem, "method": method, "dataset_source": dataset_source,
        "protocol_version": protocol_version,
        "configured_n_gen": int(n_gen),
        "configured_pop_size": int(pop_size),
        "training_size": int(training_size),
        "offline_sample_size": offline_sample_size,
        "fit_size": fit_size,
        "test_size": test_size,
        "offline_seed": int(lhs_seed), "lhs_seed": int(lhs_seed),
        "model_seed": int(model_seed),
        "opt_seed": int(opt_seed),
        "subset_indices_hash": _subset_indices_hash(data),
        "run_id": (
            f"{dataset_source}|{protocol_version}|G{int(n_gen)}|P{int(pop_size)}|"
            f"{problem}|{method}|N{training_size}|"
            f"offline{lhs_seed}|opt{opt_seed}"
        ),
        "MSEsur_real": np.nan, "HVreal": np.nan,
        "HVreal_75th": np.nan, "HVreal_50th": np.nan,
        "surrogate_normalization_source": (
            "selected_offline_subset_N_only"
            if dataset_source == "official_pool"
            else "model_fit_subset_only"
        ),
        "objective_normalization_source": (
            "official_train_test_pool_evaluation_only"
            if dataset_source == "official_pool"
            else "current_surrogate_fit_subset"
        ),
        "objective_min": "", "objective_max": "",
        "hv_reference_point_normalized": "",
        "final_output_target": int(pop_size) if dataset_source == "official_pool" else np.nan,
        "submitted_solution_count": 0,
        "number_of_feasible_solutions": 0,
        "optimizer_generation_count": np.nan,
        "surrogate_evaluation_count": np.nan,
        "runtime_surrogate_training": float(training_time),
        "runtime_optimization": np.nan, "status": "failed", "error_message": "",
        "bnn_selected_steps": "", "bnn_cv_fold_best_steps": "",
        "bnn_cv_fold_best_losses": "",
    }


def _prepare_predictor_group(
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    spec,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
):
    """Train one final surrogate shared by normal, DR, and EBU-DR."""

    from src.metrics import candidate_metric_context
    from src.opt_problem import build_problem

    data = load_or_create_dataset(
        output_dir,
        problem_name,
        training_size,
        lhs_seed,
        dataset_source=dataset_source,
        subset_cache_root=subset_cache_root,
        all_sample_sizes=all_sample_sizes,
    )
    problem = build_problem(problem_name=problem_name)
    bnn_cv = None
    bnn_selection_time = 0.0
    if spec.family == "bnn":
        selection_started = time.perf_counter()
        set_global_seed(int(lhs_seed))
        bnn_cv = _select_bnn_training_steps(data, int(lhs_seed))
        bnn_selection_time = time.perf_counter() - selection_started
    pair, use_surrogate, training_time, model_seed = _train_predictor(
        lhs_seed,
        spec,
        data,
        bnn_steps=(bnn_cv["selected_steps"] if bnn_cv is not None else None),
    )
    training_time += bnn_selection_time
    mse_pre = None
    if spec.category == "hidden":
        from src.experiment import compute_surrogate_test_mse

        mse_pre = float(compute_surrogate_test_mse(
            problem, problem_name, pair[0], pair[1], use_surrogate,
            data["X_test"], data["y_test"], models=pair))
    objective_values = data.get("metric_reference_values", data["y_train"])
    hv, obj_min, obj_max = candidate_metric_context(
        problem_name, problem, objective_values,
    )
    return {
        "data": data,
        "problem": problem,
        "pair": pair,
        "use_surrogate": use_surrogate,
        "training_time": training_time,
        "bnn_model_selection_seconds": bnn_selection_time,
        "model_seed": model_seed,
        "surrogate_fit_id": uuid.uuid4().hex,
        "mse_pre": mse_pre,
        "hv": hv,
        "obj_min": obj_min,
        "obj_max": obj_max,
        "normalized_ref_point": hv.ref_point,
        "bnn_cv": bnn_cv,
    }


def _save_candidate_archive(output_dir, row, arrays):
    output_dir = Path(output_dir)
    directory = output_dir / "candidates" / row["method"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        f"{row['problem']}_N{row['training_size']}_offline{row['offline_seed']}"
        f"_opt{row['opt_seed']}_{uuid.uuid4().hex}.npz"
    )
    temporary = path.with_suffix(".tmp.npz")
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path.relative_to(output_dir))


def _run_prepared_predictor_method(
    prepared,
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    spec,
    opt_seeds,
    n_gen,
    pop_size,
    dataset_source="lhs",
    survival_bundle=None,
    evaluation_timing=None,
):
    """Run one survival method against an already-trained final surrogate."""

    from src.experiment import run_experiment
    from src.generation_history import history_generations, history_to_json

    data = prepared["data"]
    problem = prepared["problem"]
    pair = prepared["pair"]
    use_surrogate = prepared["use_surrogate"]
    mse_pre = prepared.get("mse_pre")
    hv = prepared["hv"]
    obj_min = prepared["obj_min"]
    obj_max = prepared["obj_max"]
    normalized_ref_point = prepared["normalized_ref_point"]
    if survival_bundle is None:
        survival, survival_training_time = _survival(
            spec,
            pair,
            data,
            output_dir=output_dir,
            problem_name=problem_name,
            training_size=training_size,
            offline_seed=lhs_seed,
        )
    else:
        survival, survival_training_time = survival_bundle
    training_time = prepared["training_time"] + survival_training_time
    model_seed = prepared["model_seed"]
    bnn_cv = prepared.get("bnn_cv")
    bnn_fields = {}
    if bnn_cv is not None:
        bnn_fields = {
            "bnn_selected_steps": json.dumps(
                np.asarray(bnn_cv["selected_steps"], dtype=int).tolist()
            ),
            "bnn_cv_fold_best_steps": json.dumps(
                np.asarray(bnn_cv["fold_best_steps"], dtype=int).tolist()
            ),
            "bnn_cv_fold_best_losses": json.dumps(
                np.asarray(bnn_cv["fold_best_losses"], dtype=float).tolist()
            ),
        }
    rows = []
    # The trained surrogate is shared; optimizer failures are recorded per seed.
    for opt_seed in opt_seeds:
        row = _base_row(
            problem_name,
            spec.name,
            training_size,
            lhs_seed,
            model_seed,
            opt_seed,
            training_time,
            data=data,
            dataset_source=dataset_source,
            n_gen=n_gen,
            pop_size=pop_size,
        )
        row.update(bnn_fields)
        row["surrogate_fit_id"] = prepared.get("surrogate_fit_id", "")
        if mse_pre is not None:
            row["MSEpre"] = mse_pre
        started = time.perf_counter()
        try:
            set_global_seed(
                int(opt_seed)
                if dataset_source == "official_pool"
                else int(lhs_seed) * 1000 + int(opt_seed)
            )
            initial_population = (
                optimization_initial_population(
                    data.get("X_offline", data["X_train"]), pop_size, opt_seed
                )
                if dataset_source == "official_pool"
                else None
            )
            results = run_experiment(
                problem=problem, problem_name=problem_name, n_gen=n_gen, pop_size=pop_size,
                use_surrogate=use_surrogate, model_f1=pair[0], model_f2=pair[1],
                survival_function=survival, obj_min=obj_min, obj_max=obj_max, hv=hv,
                use_callback=False, seeds=[int(opt_seed)], optimizer_name=spec.optimizer_name,
                print_normalization_info=False, mse_test=mse_pre,
                report_test_mse=mse_pre is not None,
                plot_seed_objectives=False, models=pair,
                initial_population=initial_population,
                final_output_size=(
                    int(pop_size) if dataset_source == "official_pool" else None
                ),
                return_candidate_arrays=True,
                history_generations=history_generations(n_gen),
                **({"evaluation_timing": evaluation_timing} if evaluation_timing is not None else {}),
            )
            detail = results["run_details"][0]
            no_feasible = bool(detail.get("no_feasible_solution"))
            hv_percentiles = _hv_percentile_fields(detail)
            required_metrics = (
                detail["mse_sur_real"],
                detail["hv_real"],
                *hv_percentiles.values(),
            )
            if mse_pre is not None:
                required_metrics = (mse_pre, *required_metrics)
            metrics_finite = all(np.isfinite(float(value)) for value in required_metrics)
            failed_reason = (
                str(detail.get("no_feasible_reason") or "no feasible final solution")
                if no_feasible
                else "non-finite required evaluation metric"
            )
            if metrics_finite and not no_feasible:
                row["candidate_file"] = _save_candidate_archive(
                    output_dir, row, detail["candidate_arrays"],
                )
            row.update({
                "MSEsur_real": float(detail["mse_sur_real"]),
                "HVreal": float(detail["hv_real"]),
                **hv_percentiles,
                "generation_metrics": history_to_json(detail.get("generation_metrics")),
                "objective_min": json.dumps(np.asarray(obj_min).tolist()),
                "objective_max": json.dumps(np.asarray(obj_max).tolist()),
                "hv_reference_point_normalized": json.dumps(
                    np.asarray(normalized_ref_point).tolist()
                ),
                "final_output_target": detail.get("final_output_target", np.nan),
                "submitted_solution_count": int(
                    detail.get("submitted_solution_count", 0)
                ),
                "number_of_feasible_solutions": int(detail["solution_count"]),
                "optimizer_generation_count": int(
                    detail.get("optimizer_generation_count", n_gen)
                ),
                "surrogate_evaluation_count": int(
                    detail.get("surrogate_evaluation_count", n_gen * pop_size)
                ),
                "runtime_optimization": float(detail["time"]),
                "status": "success" if metrics_finite and not no_feasible else "failed",
                "error_message": "" if metrics_finite and not no_feasible else failed_reason,
            })
        except Exception as error:
            row["runtime_optimization"] = time.perf_counter() - started
            row["error_message"] = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
        rows.append(row)
    return rows, pair


def _run_qr_fork_task(task):
    """Run one QR method/seed task using predictors inherited by ``fork``."""

    from experiments.worker_runtime import initialize_worker_threads
    from threadpoolctl import threadpool_limits

    initialize_worker_threads(1)
    state = _QR_FORK_STATE
    if state is None:
        raise RuntimeError("QR fork worker state was not initialized.")
    task_index, method_index, opt_seed = task
    entry = state["methods"][method_index]
    with threadpool_limits(limits=1):
        rows, _ = _run_prepared_predictor_method(
            state["prepared"],
            state["output_dir"],
            state["problem_name"],
            state["training_size"],
            state["lhs_seed"],
            entry["spec"],
            (opt_seed,),
            state["n_gen"],
            state["pop_size"],
            dataset_source=state["dataset_source"],
            survival_bundle=entry["survival_bundle"],
        )
    return task_index, rows[0]


def _persist_qr_models_for_fork(models_pair):
    """Load the selected AutoGluon inference graph before optimizer forks."""

    for model in models_pair:
        persist = getattr(model, "persist", None)
        if callable(persist):
            persist(models="best", with_ancestors=True, max_memory=0.8)
            continue
        persist = getattr(model, "persist_models", None)
        if callable(persist):
            persist(models="best", with_ancestors=True, max_memory=0.8)


def _run_qr_predictor_family_group_parallel(
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    method_opt_seeds,
    n_gen,
    pop_size,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
    append_completed=False,
    optimization_workers=1,
    replace_paired=False,
):
    """Share one QR fit across process-parallel method/seed optimizations.

    The formal server path is Linux-only because ``fork`` is what keeps the
    two fitted AutoGluon predictors physically shared.  Platforms without
    ``fork`` transparently retain the deterministic sequential implementation.
    """

    global _QR_FORK_STATE

    method_opt_seeds = tuple(
        (str(method), tuple(int(seed) for seed in seeds))
        for method, seeds in method_opt_seeds
    )
    specs = tuple(METHOD_REGISTRY[method] for method, _ in method_opt_seeds)
    with ExitStack() as optimization_phase:
        with _QR_FIT_GATE or nullcontext(), ExitStack() as fitting_phase:
            fitting_phase.enter_context(_reserve_qr_cpus(_QR_PIPELINE_FIT_CPUS, require_all=True))
            print(
                "[qr-phase] fitting shared final AutoGluon predictors",
                flush=True,
            )
            prepared = _prepare_predictor_group(
                output_dir,
                problem_name,
                training_size,
                lhs_seed,
                specs[0],
                dataset_source=dataset_source,
                subset_cache_root=subset_cache_root,
                all_sample_sizes=all_sample_sizes,
            )
            print(
                "[qr-phase] final predictors ready | "
                f"training_seconds={float(prepared.get('training_time', 0.0)):.3f}",
                flush=True,
            )

            method_entries = []
            tasks = []
            task_index = 0
            for (method, opt_seeds), spec in zip(method_opt_seeds, specs):
                survival_started = time.perf_counter()
                print(f"[qr-phase] preparing survival | method={method}", flush=True)
                survival_bundle = _survival(
                    spec,
                    prepared["pair"],
                    prepared["data"],
                    output_dir=output_dir,
                    problem_name=problem_name,
                    training_size=training_size,
                    offline_seed=lhs_seed,
                )
                print(
                    f"[qr-phase] survival ready | method={method} | "
                    f"seconds={time.perf_counter() - survival_started:.3f}",
                    flush=True,
                )
                method_index = len(method_entries)
                method_entries.append({
                    "method": method,
                    "spec": spec,
                    "survival_bundle": survival_bundle,
                })
                for opt_seed in opt_seeds:
                    tasks.append((task_index, method_index, int(opt_seed)))
                    task_index += 1

            if not tasks:
                return [], prepared["pair"]
            fitting_phase.close()
            requested_workers = min(
                max(1, int(optimization_workers)), QR_MAX_OPTIMIZATION_WORKERS, len(tasks),
            )
            if "fork" not in mp.get_all_start_methods():
                requested_workers = 1
            optimization_workers = optimization_phase.enter_context(_reserve_qr_cpus(requested_workers))

        if optimization_workers == 1:
            rows = []
            for method_index, ((_, opt_seeds), spec) in enumerate(
                zip(method_opt_seeds, specs)
            ):
                method_rows, _ = _run_prepared_predictor_method(
                    prepared,
                    output_dir,
                    problem_name,
                    training_size,
                    lhs_seed,
                    spec,
                    opt_seeds,
                    n_gen,
                    pop_size,
                    dataset_source=dataset_source,
                    survival_bundle=method_entries[method_index]["survival_bundle"],
                )
                rows.extend(method_rows)
                if append_completed:
                    append_rows(Path(output_dir), method_rows, replace_paired=replace_paired)
            return rows, prepared["pair"]

        _persist_qr_models_for_fork(prepared["pair"])
        print(
            f"[qr-phase] starting parallel optimization | tasks={len(tasks)} | "
            f"workers={optimization_workers}",
            flush=True,
        )
        _QR_FORK_STATE = {
            "prepared": prepared,
            "methods": method_entries,
            "output_dir": Path(output_dir),
            "problem_name": problem_name,
            "training_size": int(training_size),
            "lhs_seed": int(lhs_seed),
            "n_gen": int(n_gen),
            "pop_size": int(pop_size),
            "dataset_source": dataset_source,
        }
        rows_by_method = [[] for _ in method_opt_seeds]
        try:
            context = mp.get_context("fork")
            with ProcessPoolExecutor(
                max_workers=optimization_workers, mp_context=context,
            ) as executor:
                futures = []
                pool_error = None
                for task in tasks:
                    try:
                        futures.append(executor.submit(_run_qr_fork_task, task))
                    except BrokenProcessPool as error:
                        pool_error = error
                        break
                for future in as_completed(futures):
                    try:
                        index, row = future.result()
                    except BrokenProcessPool as error:
                        # Drain successful futures so complete method batches can still be saved.
                        pool_error = error
                        continue
                    method_index = tasks[index][1]
                    method_rows = rows_by_method[method_index]
                    method_rows.append((index, row))
                    if len(method_rows) == len(method_opt_seeds[method_index][1]):
                        method_rows.sort()
                        if append_completed:
                            append_rows(
                                Path(output_dir),
                                [result for _, result in method_rows],
                                replace_paired=replace_paired,
                            )
                if pool_error is not None:
                    raise pool_error
        finally:
            _QR_FORK_STATE = None

        rows = [row for method_rows in rows_by_method for _, row in method_rows]
        return rows, prepared["pair"]


def _run_predictor_family_group(
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    method_opt_seeds,
    n_gen,
    pop_size,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
    append_completed=False,
    replace_paired=False,
):
    """Train one surrogate and run the selected primary variants."""

    method_opt_seeds = tuple(
        (str(method), tuple(int(seed) for seed in seeds))
        for method, seeds in method_opt_seeds
    )
    specs = tuple(METHOD_REGISTRY[method] for method, _ in method_opt_seeds)
    if not specs:
        raise ValueError("method_opt_seeds must contain at least one method.")
    families = {spec.family for spec in specs}
    if len(families) != 1:
        raise ValueError("A shared-surrogate group must use one surrogate family.")
    categories = {spec.category for spec in specs}
    if not categories.issubset(PRIMARY_CATEGORIES):
        if not (len(specs) == 1 and categories == {"hidden"}):
            raise ValueError("Only primary variants can share a surrogate group.")

    prepared = _prepare_predictor_group(
        output_dir,
        problem_name,
        training_size,
        lhs_seed,
        specs[0],
        dataset_source=dataset_source,
        subset_cache_root=subset_cache_root,
        all_sample_sizes=all_sample_sizes,
    )
    rows = []
    for (method, opt_seeds), spec in zip(method_opt_seeds, specs):
        try:
            method_rows, _ = _run_prepared_predictor_method(
                prepared,
                output_dir,
                problem_name,
                training_size,
                lhs_seed,
                spec,
                opt_seeds,
                n_gen,
                pop_size,
                dataset_source=dataset_source,
            )
        except Exception as error:
            message = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            mse_pre = prepared.get("mse_pre")
            bnn_cv = prepared.get("bnn_cv")
            bnn_fields = {}
            if bnn_cv is not None:
                bnn_fields = {
                    "bnn_selected_steps": json.dumps(
                        np.asarray(bnn_cv["selected_steps"], dtype=int).tolist()
                    ),
                    "bnn_cv_fold_best_steps": json.dumps(
                        np.asarray(
                            bnn_cv["fold_best_steps"], dtype=int
                        ).tolist()
                    ),
                    "bnn_cv_fold_best_losses": json.dumps(
                        np.asarray(
                            bnn_cv["fold_best_losses"], dtype=float
                        ).tolist()
                    ),
                }
            method_rows = [
                dict(
                    _base_row(
                        problem_name,
                        method,
                        training_size,
                        lhs_seed,
                        prepared["model_seed"],
                        seed,
                        prepared["training_time"],
                        data=prepared["data"],
                        dataset_source=dataset_source,
                        n_gen=n_gen,
                        pop_size=pop_size,
                    ),
                    surrogate_fit_id=prepared.get("surrogate_fit_id", ""),
                    error_message=message,
                    **({"MSEpre": mse_pre} if mse_pre is not None else {}),
                    **bnn_fields,
                )
                for seed in opt_seeds
            ]
        rows.extend(method_rows)
        if append_completed:
            append_rows(Path(output_dir), method_rows, replace_paired=replace_paired)
    return rows, prepared["pair"]


def _run_predictor_group(
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    spec,
    opt_seeds,
    n_gen,
    pop_size,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
):
    """Compatibility wrapper for a single predictor method."""

    return _run_predictor_family_group(
        output_dir,
        problem_name,
        training_size,
        lhs_seed,
        ((spec.name, opt_seeds),),
        n_gen,
        pop_size,
        dataset_source=dataset_source,
        subset_cache_root=subset_cache_root,
        all_sample_sizes=all_sample_sizes,
    )


def _run_baseline_group(
    output_dir,
    problem_name,
    training_size,
    lhs_seed,
    spec,
    opt_seeds,
    n_gen=100,
    pop_size=100,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
):
    # Reuse the exact uploaded baseline runners, replacing only their data hooks
    # so every method sees the shared paired dataset.
    from experiments.baseline import batch_experiments as batch
    from src.metrics import candidate_metric_context
    from src.opt_problem import build_problem

    data = load_or_create_dataset(
        output_dir,
        problem_name,
        training_size,
        lhs_seed,
        dataset_source=dataset_source,
        subset_cache_root=subset_cache_root,
        all_sample_sizes=all_sample_sizes,
    )
    problem = build_problem(problem_name=problem_name)
    metrics = candidate_metric_context(
        problem_name,
        problem,
        objective_values=data.get("metric_reference_values", data["y_train"]),
    )
    hv, metric_obj_min, metric_obj_max = metrics
    metric_row = {
        "objective_min": json.dumps(np.asarray(metric_obj_min).tolist()),
        "objective_max": json.dumps(np.asarray(metric_obj_max).tolist()),
        "hv_reference_point_normalized": json.dumps(
            np.asarray(hv.ref_point).tolist()
        ),
    }
    config = {
        "sample_size": int(training_size), "train_seed": int(lhs_seed),
        "model_seed": int(_dataset_scalar(data, "model_seed", lhs_seed)),
        "test_seed": int(np.asarray(data.get("test_seed", 0))),
        "dataset_source": dataset_source,
        "n_gen": int(n_gen),
        "pop_size": int(pop_size),
    }
    if spec.family == "ddmoea_gan":
        config["ddmoea_gan"] = dict(_root_config.get("ddmoea_gan") or {})
    runner = {
        "prob_rvea": batch._run_prob_rvea_problem,
        "prob_moead": batch._run_prob_moead_problem,
        "tgpr_mo": batch._run_tgpr_mo_problem,
        "ddmoea_gan": batch._run_ddmoea_gan_problem,
    }[spec.family]
    original_train, original_test = batch.generate_offline_dataset, batch.generate_offline_test_dataset
    original_initial = batch.initial_population_from_offline_dataset
    def paired_initial_population(
        x_data,
        population_size=batch.POPULATION_SIZE,
        seed=None,
    ):
        if dataset_source == "official_pool":
            if seed is None:
                raise ValueError(
                    "official_pool initial populations require optimization seed."
                )
            return optimization_initial_population(
                data.get("X_offline", x_data), population_size, seed
            )
        x_data = np.asarray(x_data, dtype=float)
        population_size = int(population_size)
        if len(x_data) >= population_size:
            return x_data[:population_size].copy()
        repeats = int(np.ceil(population_size / len(x_data)))
        return np.tile(x_data, (repeats, 1))[:population_size].copy()
    batch.generate_offline_dataset = lambda *args, **kwargs: (data["X_train"], data["y_train"])
    batch.generate_offline_test_dataset = lambda *args, **kwargs: (data["X_test"], data["y_test"])
    batch.initial_population_from_offline_dataset = paired_initial_population
    set_global_seed(lhs_seed)
    started = time.perf_counter()
    try:
        details = runner(problem_name, problem, config, list(opt_seeds), metrics=metrics)
    finally:
        batch.generate_offline_dataset, batch.generate_offline_test_dataset = original_train, original_test
        batch.initial_population_from_offline_dataset = original_initial
    total = time.perf_counter() - started
    training_time = max(0.0, total - sum(float(item.get("time", 0.0)) for item in details))
    rows = []
    for detail in details:
        opt_seed = int(detail["seed"])
        row = _base_row(
            problem_name,
            spec.name,
            training_size,
            lhs_seed,
            lhs_seed,
            opt_seed,
            training_time,
            data=data,
            dataset_source=dataset_source,
            n_gen=n_gen,
            pop_size=pop_size,
        )
        row.update(metric_row)
        row.update({
            "optimizer_generation_count": detail.get(
                "optimizer_generation_count", np.nan
            ),
            "surrogate_evaluation_count": detail.get(
                "surrogate_evaluation_count", np.nan
            ),
            "final_output_target": detail.get("final_output_target", np.nan),
            "submitted_solution_count": detail.get(
                "submitted_solution_count", 0
            ),
        })
        if detail.get("error_message"):
            row.update({
                "MSEpre": float(detail["offline_test_mse"]),
                "runtime_optimization": float(detail["time"]),
                "error_message": str(detail["error_message"]),
            })
        elif detail.get("no_feasible_solution"):
            row.update({
                "MSEpre": float(detail.get("offline_test_mse", np.nan)),
                "runtime_optimization": float(detail["time"]),
                "error_message": str(
                    detail.get("no_feasible_reason")
                    or "no feasible final solution"
                ),
            })
        else:
            hv_percentiles = _hv_percentile_fields(detail)
            required_metrics = (
                detail.get("offline_test_mse"),
                detail.get("mse_sur_real"),
                detail.get("hv_real"),
                *hv_percentiles.values(),
            )
            metrics_finite = all(
                value is not None and np.isfinite(float(value))
                for value in required_metrics
            )
            row.update({
                "MSEpre": float(detail["offline_test_mse"]),
                "MSEsur_real": float(detail["mse_sur_real"]),
                "HVreal": float(detail["hv_real"]),
                **hv_percentiles,
                "number_of_feasible_solutions": int(detail["solution_count"]),
                "runtime_optimization": float(detail["time"]),
                "status": "success" if metrics_finite else "failed",
                "error_message": (
                    "" if metrics_finite else "non-finite required evaluation metric"
                ),
            })
            if metrics_finite and "candidate_arrays" in detail:
                row["candidate_file"] = _save_candidate_archive(
                    output_dir, row, detail["candidate_arrays"],
                )
        rows.append(row)
    return rows


def run_group(
    output_dir: Path,
    problem: str,
    training_size: int,
    lhs_seed: int,
    method: str,
    opt_seeds: Iterable[int],
    n_gen=100,
    pop_size=100,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
):
    """Run one cache group and stop immediately on the first error."""
    output_dir = Path(output_dir)
    spec = METHOD_REGISTRY[method]
    opt_seeds = tuple(int(seed) for seed in opt_seeds)
    try:
        if spec.family in BASELINE_FAMILIES:
            rows = _run_baseline_group(
                output_dir,
                problem,
                training_size,
                lhs_seed,
                spec,
                opt_seeds,
                n_gen=int(n_gen),
                pop_size=int(pop_size),
                dataset_source=dataset_source,
                subset_cache_root=subset_cache_root,
                all_sample_sizes=all_sample_sizes,
            )
            return rows, ()
        return _run_predictor_group(
            output_dir,
            problem,
            training_size,
            lhs_seed,
            spec,
            opt_seeds,
            int(n_gen),
            int(pop_size),
            dataset_source=dataset_source,
            subset_cache_root=subset_cache_root,
            all_sample_sizes=all_sample_sizes,
        )
    except Exception as error:
        message = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
        rows = [
            dict(
                _base_row(
                    problem,
                    method,
                    training_size,
                    lhs_seed,
                    lhs_seed,
                    seed,
                    0.0,
                    dataset_source=dataset_source,
                    n_gen=n_gen,
                    pop_size=pop_size,
                ),
                error_message=message,
            )
            for seed in opt_seeds
        ]
        return rows, ()


def run_predictor_family_group(
    output_dir: Path,
    problem: str,
    training_size: int,
    lhs_seed: int,
    method_opt_seeds,
    n_gen=100,
    pop_size=100,
    dataset_source="lhs",
    subset_cache_root=None,
    all_sample_sizes=None,
    optimization_workers=1,
    replace_paired=False,
):
    """Run normal/DR/EBU-DR for one family with one shared final surrogate."""

    output_dir = Path(output_dir)
    method_opt_seeds = tuple(
        (str(method), tuple(int(seed) for seed in seeds))
        for method, seeds in method_opt_seeds
    )
    try:
        specs = tuple(
            METHOD_REGISTRY[method] for method, _ in method_opt_seeds
        )
        if (
            specs
            and {spec.family for spec in specs} == {"qr"}
            and (int(optimization_workers) > 1 or _QR_CPU_BUDGET is not None)
        ):
            return _run_qr_predictor_family_group_parallel(
                output_dir,
                problem,
                training_size,
                lhs_seed,
                method_opt_seeds,
                int(n_gen),
                int(pop_size),
                dataset_source=dataset_source,
                subset_cache_root=subset_cache_root,
                all_sample_sizes=all_sample_sizes,
                append_completed=True,
                optimization_workers=int(optimization_workers),
                replace_paired=replace_paired,
            )
        return _run_predictor_family_group(
            output_dir,
            problem,
            training_size,
            lhs_seed,
            method_opt_seeds,
            int(n_gen),
            int(pop_size),
            dataset_source=dataset_source,
            subset_cache_root=subset_cache_root,
            all_sample_sizes=all_sample_sizes,
            append_completed=True,
            replace_paired=replace_paired,
        )
    except BrokenProcessPool:
        raise
    except Exception as error:
        message = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
        rows = []
        for method, opt_seeds in method_opt_seeds:
            rows.extend(
                dict(
                    _base_row(
                        problem,
                        method,
                        training_size,
                        lhs_seed,
                        lhs_seed,
                        seed,
                        0.0,
                        dataset_source=dataset_source,
                        n_gen=n_gen,
                        pop_size=pop_size,
                    ),
                    error_message=message,
                )
                for seed in opt_seeds
            )
        return rows, ()


def cleanup_model_storage(model_objects) -> None:
    """Delete temporary model directories after their result rows are durable."""
    for model in model_objects:
        finalizer = getattr(model, "_experiment_cleanup_finalizer", None)
        if finalizer is not None and finalizer.alive:
            finalizer()


def valid_success(row: dict) -> bool:
    if row.get("status") != "success":
        return False
    try:
        names = ("MSEsur_real", "HVreal", "HVreal_75th", "HVreal_50th")
        spec = METHOD_REGISTRY.get(str(row.get("method", "")))
        if spec is None or spec.category not in PRIMARY_CATEGORIES:
            names = ("MSEpre", *names)
        return all(np.isfinite(float(row[name])) for name in names)
    except (KeyError, TypeError, ValueError):
        return False


def has_required_candidate_archive(output_dir, row):
    from experiments.result_recording import candidate_archive_exists

    spec = METHOD_REGISTRY.get(row.get("method"))
    if spec is None:
        return True
    if spec.family in BASELINE_FAMILIES and row.get("problem") not in DISCRETE_BENCHMARK_PROBLEMS:
        return True
    return candidate_archive_exists(output_dir, row)


def read_result_rows(output_dir: Path) -> list[dict]:
    rows = []
    output_dir = Path(output_dir)
    paths = sorted(output_dir.glob("exp*_results.csv"))
    paths += raw_result_paths(output_dir / "csv")
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _result_key(row: dict) -> tuple:
    configured_n_gen, configured_pop_size = result_optimizer_settings(row)
    return (
        str(row.get("dataset_source") or "lhs"),
        result_protocol_version(row),
        configured_n_gen,
        configured_pop_size,
        str(row["problem"]),
        str(row["method"]),
        int(row["training_size"]),
        int(row["lhs_seed"]),
        int(row["opt_seed"]),
    )


def _logical_result_key(row: dict) -> tuple:
    """Result identity without protocol, used to retire superseded rows."""

    configured_n_gen, configured_pop_size = result_optimizer_settings(row)
    return (
        str(row.get("dataset_source") or "lhs"),
        configured_n_gen,
        configured_pop_size,
        str(row["problem"]),
        str(row["method"]),
        int(row["training_size"]),
        int(row["lhs_seed"]),
        int(row["opt_seed"]),
    )


def _is_current_protocol_row(row: dict) -> bool:
    method = str(row.get("method") or "")
    if method not in METHOD_REGISTRY:
        return False
    source = str(row.get("dataset_source") or "lhs")
    return result_protocol_version(row) == current_protocol_version(source, method, row.get("problem"))


def _drop_superseded_protocol_rows(rows: Iterable[dict]) -> list[dict]:
    """Drop stale rows only when the same logical run has a current row."""

    rows = list(rows)
    current_keys = {
        _logical_result_key(row) for row in rows if _is_current_protocol_row(row)
    }
    return [
        row
        for row in rows
        if _logical_result_key(row) not in current_keys
        or _is_current_protocol_row(row)
    ]


def _result_csv_path(raw_dir: Path, row: dict) -> Path:
    """Route primary methods and discrete baselines to cross-problem CSVs."""

    problem_index = {name: i + 1 for i, name in enumerate(PROBLEMS)}
    method = str(row.get("method") or "")
    spec = METHOD_REGISTRY.get(method)
    if spec is not None and spec.category in PRIMARY_CATEGORIES:
        optimizer_tag = (
            "" if spec.optimizer_name == "NSGA-II"
            else f"_{spec.optimizer_name.lower().replace('-', '_')}"
        )
        return Path(raw_dir) / f"results_{spec.family}{optimizer_tag}_{spec.category}.csv"
    if spec is not None and spec.family in BASELINE_FAMILIES:
        from experiments.result_recording import baseline_result_path

        return baseline_result_path(Path(raw_dir).parent, method)
    return Path(raw_dir) / f"exp{problem_index[row['problem']]}_results.csv"


def raw_result_paths(raw_dir: Path) -> list[Path]:
    """Find runner CSVs with the current layout last for resume precedence."""
    raw_dir = Path(raw_dir)
    patterns = ("exp*_results.csv", "surrogate_*_results.csv", "*_NSGA-II_results.csv", "results_*.csv")
    paths = [path for pattern in patterns for path in sorted(raw_dir.glob(pattern))]
    from experiments.result_recording import baseline_result_path

    for method, spec in METHOD_REGISTRY.items():
        if spec.family in BASELINE_FAMILIES:
            path = baseline_result_path(raw_dir.parent, method)
            if path.is_file():
                paths.append(path)
    return list(dict.fromkeys(paths))


@contextmanager
def _lock_result_csv(path):
    # The lock must outlive any atomic replacement of the CSV itself.
    with path.with_name(f"{path.name}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _replace_result_csv(path, fields, rows):
    with NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            os.chmod(temporary, path.stat().st_mode & 0o777)
            writer = csv.DictWriter(handle, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _drop_duplicate_success_rows(output_dir, rows):
    from src.metrics import evaluation_references_are_current

    def resume_quality(row):
        return (
            evaluation_references_are_current(row),
            has_required_candidate_archive(output_dir, row),
        )

    latest = {}
    discarded = set()
    for index, row in enumerate(rows):
        if not valid_success(row):
            continue
        key = _result_key(row)
        previous = latest.get(key)
        if previous is not None:
            if resume_quality(rows[previous]) > resume_quality(row):
                discarded.add(index)
                continue
            discarded.add(previous)
        latest[key] = index
    return [row for index, row in enumerate(rows) if index not in discarded]


def append_rows(output_dir: Path, rows: Iterable[dict], *, replace_paired=False) -> int:
    """Append missing rows and replace eligible successful rows in place."""
    from src.metrics import evaluation_references_are_current

    output_dir = Path(output_dir)
    raw_dir = output_dir / "csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows_by_path = {}
    for row in rows:
        path = _result_csv_path(raw_dir, row)
        rows_by_path.setdefault(path, []).append(row)
    written = 0
    for path, pending_rows in rows_by_path.items():
        with _lock_result_csv(path):
            with path.open("a+", newline="", encoding="utf-8") as handle:
                handle.seek(0)
                reader = csv.DictReader(handle)
                existing_rows = list(reader)
                existing_fields = tuple(reader.fieldnames or ())
            spec = METHOD_REGISTRY.get(pending_rows[0]["method"])
            result_fields = RESULT_FIELDS
            # Preserve the test-metric column in historical primary files.
            if (
                spec is not None and spec.category in PRIMARY_CATEGORIES
                and "MSEpre" not in existing_fields
                and all(row.get("MSEpre") in (None, "") for row in pending_rows)
            ):
                result_fields = PRIMARY_RESULT_FIELDS
            pending_current_keys = {
                _logical_result_key(row)
                for row in pending_rows
                if _is_current_protocol_row(row)
            }
            retained_rows = [
                row
                for row in existing_rows
                if _logical_result_key(row) not in pending_current_keys
                or _is_current_protocol_row(row)
            ]
            successful_keys = {
                _result_key(row): row
                for row in retained_rows if valid_success(row)
            }
            failed_fingerprints = {
                (_result_key(row), row.get("status", ""), row.get("error_message", ""))
                for row in retained_rows if not valid_success(row)
            }
            replaced_keys = set()
            new_rows = []
            for row in pending_rows:
                key = _result_key(row)
                fit_id = row.get("surrogate_fit_id")
                successful = valid_success(row)
                previous = successful_keys.get(key)
                if previous is not None:
                    if not successful:
                        continue
                    refreshes_metrics = (
                        evaluation_references_are_current(row)
                        and not evaluation_references_are_current(previous)
                    )
                    restores_candidate = (
                        has_required_candidate_archive(output_dir, row)
                        and not has_required_candidate_archive(output_dir, previous)
                    )
                    new_paired_fit = (
                        replace_paired and fit_id and previous.get("surrogate_fit_id") != fit_id
                    )
                    if not (refreshes_metrics or restores_candidate or new_paired_fit):
                        continue
                    replaced_keys.add(key)
                fingerprint = (key, row.get("status", ""), row.get("error_message", ""))
                if not successful and fingerprint in failed_fingerprints:
                    continue
                new_rows.append(row)
                if successful:
                    successful_keys[key] = row
                else:
                    failed_fingerprints.add(fingerprint)
            if replaced_keys:
                retained_rows = [
                    row for row in retained_rows
                    if _result_key(row) not in replaced_keys or not valid_success(row)
                ]
                new_rows = [
                    row for row in new_rows
                    if not valid_success(row) or successful_keys[_result_key(row)] is row
                ]
            if len(retained_rows) != len(existing_rows) or (existing_fields and existing_fields != result_fields):
                _replace_result_csv(path, result_fields, [*retained_rows, *new_rows])
            elif new_rows:
                with path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, result_fields, extrasaction="ignore")
                    if not existing_fields:
                        writer.writeheader()
                    writer.writerows(new_rows)
                    handle.flush()
                    os.fsync(handle.fileno())
            written += len(new_rows)
    return written


def reconcile_result_csvs(output_dir: Path) -> int:
    """Import legacy results and remove superseded or duplicate successes."""
    output_dir = Path(output_dir)
    raw_dir = output_dir / "csv"
    raw_dir.mkdir(parents=True, exist_ok=True)
    legacy_rows = []
    for path in sorted(output_dir.glob("exp*_results.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            legacy_rows.extend(csv.DictReader(handle))
    written = append_rows(output_dir, legacy_rows) if legacy_rows else 0

    rows_to_move = []
    for path in sorted(raw_result_paths(raw_dir)):
        with _lock_result_csv(path):
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            retained = []
            for row in rows:
                if _result_csv_path(raw_dir, row) == path:
                    retained.append(row)
                else:
                    rows_to_move.append(row)
            if len(retained) != len(rows):
                _replace_result_csv(path, reader.fieldnames, retained)
    if rows_to_move:
        written += append_rows(output_dir, rows_to_move)

    for path in sorted(raw_result_paths(raw_dir)):
        with _lock_result_csv(path):
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            retained = _drop_superseded_protocol_rows(rows)
            retained = _drop_duplicate_success_rows(output_dir, retained)
            if len(retained) != len(rows):
                _replace_result_csv(path, reader.fieldnames, retained)
    return written


def organize_cache_files(output_dir: Path) -> None:
    """Move NPZ data into place and remove obsolete persistent model caches."""
    output_dir = Path(output_dir)
    npz_directory = output_dir / "npz"
    npz_directory.mkdir(parents=True, exist_ok=True)
    for source in output_dir.glob("*_train_N*_lhs*.npz"):
        target = npz_directory / source.name
        if not target.exists():
            try:
                os.replace(source, target)
            except FileNotFoundError:
                pass

    for directory in (output_dir, output_dir / "pkl"):
        if directory.exists():
            for source in directory.glob("surrogate_*.pkl*"):
                source.unlink(missing_ok=True)
    pkl_directory = output_dir / "pkl"
    if pkl_directory.is_dir():
        try:
            pkl_directory.rmdir()
        except OSError:
            pass
    shutil.rmtree(EXPERIMENTS_DIR / "AutogluonModels", ignore_errors=True)


def write_manifest(output_dir: Path, payload: dict) -> None:
    path = Path(output_dir) / "experiment_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_run_method_settings(result_dir):
    """Read portable method settings, or the config path in an older manifest."""
    result_dir = Path(result_dir)
    manifest_path = result_dir / "experiment_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(manifest.get("method_settings"), dict):
        return manifest["method_settings"]
    config_path = result_dir / str(manifest.get("config") or "")
    return load_config_file(config_path) if config_path.is_file() else None
