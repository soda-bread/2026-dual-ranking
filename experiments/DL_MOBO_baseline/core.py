"""Reproducible adapters for the baselines from lamda-bbo/offline-moo.

The upstream experiment entry points mix data loading, tracking, model fitting,
optimization, and evaluation.  This module keeps the algorithms but plugs them
into this repository's paired official-pool protocol.  The DNN baselines
are trained by the upstream trainer classes (``official_neural.py``) and
searched as upstream ``MOEASolver`` does; MOBO-Vallina runs the upstream
classes (``official_mobo.py``, ``discrete_mobo.py``).  Heavy optional imports
are intentionally lazy so ``run.py --dry-run`` works before the DL environment
is installed.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import yaml

from experiments.DL_MOBO_baseline import BASELINE_NAMES, PROTOCOL_VERSION, VALLINA_NAMES
from experiments.shared_settings import apply_shared_settings
from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS, canonical_problem_name

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFLINE_MOO_ROOT = REPO_ROOT / "external" / "offline-moo"

# Shared keys of the three upstream neural Vallina configurations.
VALLINA_ALGORITHM_KEYS = (
    "data_pruning",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
)
# Keys of upstream ``configs/algorithm/End2End-GradNorm.yaml`` and
# ``MultiHead-GradNorm.yaml``, which hold the same entries.
GRADNORM_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "weight_lr",
    "weight_lr_decay",
    "gradient_alpha",
)
# Keys of upstream ``configs/algorithm/End2End-PcGrad.yaml`` and
# ``MultiHead-PcGrad.yaml``, which hold the same entries.
PCGRAD_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
)
# Keys of upstream ``configs/algorithm/MultipleModels-COM.yaml``.
COM_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "alpha",
    "alpha_lr",
    "overestimation_limit",
    "particle_lr",
    "particle_gradient_steps",
    "entropy_coefficient",
    "noise_std",
)
# Keys of upstream ``configs/algorithm/MultipleModels-IOM.yaml``.
IOM_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "alpha",
    "alpha_lr",
    "overestimation_limit",
    "particle_lr",
    "particle_gradient_steps",
    "entropy_coefficient",
    "mmd_param",
    "discriminator_lr",
    "discriminator_betas",
    "rep_lr",
    "noise_std",
)
# Keys of upstream ``configs/algorithm/MultipleModels-RoMA.yaml``.
ROMA_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "alpha",
    "sol_x_opt_lr",
    "coef_stddev",
    "inner_lr",
    "steps_per_update",
    "region",
    "updates",
    "warmup_epochs",
)
# Keys of upstream ``configs/algorithm/MultipleModels-ICT.yaml``.  The
# upstream trainer does not read if_coteach, if_reweight and interval.
ICT_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "reweight_mode",
    "ft_lr",
    "alpha",
    "beta",
    "if_coteach",
    "if_reweight",
    "num_coteaching",
    "Tmax",
    "topk",
    "K",
    "wd",
    "interval",
    "mu",
    "std",
    "noise_coefficient",
    "clamp_norm",
    "clamp_min",
    "clamp_max",
)
# Keys of upstream ``configs/algorithm/MultipleModels-TriMentoring.yaml``.
TRIMENTORING_ALGORITHM_KEYS = (
    "data_pruning",
    "data_preserved_ratio",
    "n_epochs",
    "batch_size",
    "forward_lr",
    "forward_lr_decay",
    "soft_label",
    "majority_voting",
    "Tmax",
    "ft_lr",
    "topk",
    "interval",
    "K",
    "method",
)
# Constants written in upstream ``end2end/experiment.py`` and
# ``multiple_models/experiment.py``.
NEURAL_EXPERIMENT_KEYS = ("hidden_size", "val_ratio")
# ``num_solutions`` of upstream ``configs/default.yaml``.  The upstream
# experiment hands that many best rows of each objective to the trainer, which
# IOM, RoMA, ICT and Tri-Mentoring start their particles and solutions from.
BEST_ROWS_KEY = "num_solutions"
# Methods that have their own upstream trainer: the block of the
# configuration file and the keys of the upstream algorithm file.  The
# End2End and the MultiHead model of a trainer share a block, as the three
# Vallina models share ``neural``.
TRAINER_METHODS = {
    "End2End-GradNorm": ("gradnorm", GRADNORM_ALGORITHM_KEYS),
    "End2End-PcGrad": ("pcgrad", PCGRAD_ALGORITHM_KEYS),
    "MultiHead-GradNorm": ("gradnorm", GRADNORM_ALGORITHM_KEYS),
    "MultiHead-PcGrad": ("pcgrad", PCGRAD_ALGORITHM_KEYS),
    "MultipleModels-COM": ("com", COM_ALGORITHM_KEYS),
    "MultipleModels-IOM": ("iom", IOM_ALGORITHM_KEYS),
    "MultipleModels-RoMA": ("roma", ROMA_ALGORITHM_KEYS),
    "MultipleModels-ICT": ("ict", ICT_ALGORITHM_KEYS),
    "MultipleModels-TriMentoring": ("trimentoring", TRIMENTORING_ALGORITHM_KEYS),
}
# Blocks whose trainer receives the ``num_solutions`` best rows.
BEST_ROWS_BLOCKS = ("iom", "roma", "ict", "trimentoring")
# Keys of upstream ``configs/algorithm/MOBO-Vallina.yaml``.
MOBO_ALGORITHM_KEYS = ("train_gp_data_size", "permutation_n_gen", "sequence_n_gen")
# Generations of the NSGA-II of discrete MOBO.  None: those of the run.
MOBO_GENERATION_KEYS = ("permutation_n_gen", "sequence_n_gen")
MOBO_LOGITS_ROUTE_KEY = "keep_upstream_logits_route"
# Decoding of the logits that MOBO-Vallina searches on NASBench201Test.
MOBO_TO_INTEGERS_KEY = "keep_upstream_to_integers"
# In the ``search`` block of the DNN baselines and in the ``mobo`` block.
FINAL_DESIGNS_KEY = "keep_upstream_final_designs"
# Revisions of the methods; a change invalidates the saved rows of a method.
METHOD_REVISIONS = {
    **dict.fromkeys(VALLINA_NAMES, "upstream_vallina_v2"),
    "End2End-GradNorm": "gradnorm_unpruned_90_10_v1",
    "End2End-PcGrad": "pcgrad_unpruned_90_10_v1",
    "MultiHead-GradNorm": "gradnorm_unpruned_90_10_v1",
    "MultiHead-PcGrad": "pcgrad_unpruned_90_10_v1",
    "MultipleModels-COM": "com_unpruned_90_10_v2",
    "MultipleModels-IOM": "iom_unpruned_90_10_v2",
    "MultipleModels-RoMA": "roma_unpruned_90_10_v1",
    "MultipleModels-ICT": "ict_unpruned_90_10_v1",
    "MultipleModels-TriMentoring": "trimentoring_unpruned_90_10_v1",
    "MOBO-Vallina": "upstream_mobo_v2",
}
DEFAULT_SEARCH_CONFIG = {
    "keep_upstream_to_integers": False,
    "keep_upstream_dataset_bounds": False,
    "keep_upstream_permutation_inputs": False,
    FINAL_DESIGNS_KEY: False,
}


RESULT_FIELDS = (
    "problem",
    "method",
    "dataset_source",
    "protocol_version",
    "configuration_hash",
    "training_size",
    "offline_sample_size",
    "fit_size",
    "test_size",
    "offline_seed",
    "model_seed",
    "opt_seed",
    "subset_indices_hash",
    "configured_n_gen",
    "configured_pop_size",
    "MSEpre",
    "MSEsur_real",
    "HVreal",
    "HVreal_75th",
    "HVreal_50th",
    "objective_min",
    "objective_max",
    "hv_reference_point_normalized",
    "submitted_solution_count",
    "number_of_feasible_solutions",
    "optimizer_generation_count",
    "surrogate_evaluation_count",
    "runtime_surrogate_training",
    "runtime_optimization",
    "candidate_file",
    "status",
    "error_message",
    # JSON with the metrics of generations 1, 10, 20, ... of an NSGA-II search.
    "generation_metrics",
)


@dataclass(frozen=True)
class Standardizer:
    """Column-wise z-score transform fitted only on the selected N rows."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        values = _matrix(values, "values")
        mean = np.mean(values, axis=0)
        scale = np.std(values, axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.mean) / self.scale

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * self.scale + self.mean


@dataclass(frozen=True)
class BoundsScaler:
    """Affine normalization from the true problem bounds to [0, 1]."""

    lower: np.ndarray
    span: np.ndarray

    @classmethod
    def fit(cls, lower: np.ndarray, upper: np.ndarray) -> "BoundsScaler":
        lower = np.asarray(lower, dtype=float).reshape(-1)
        upper = np.asarray(upper, dtype=float).reshape(-1)
        if lower.shape != upper.shape or not np.all(np.isfinite([lower, upper])):
            raise ValueError("MOBO requires matching finite decision bounds.")
        span = upper - lower
        if np.any(span <= 0.0):
            raise ValueError("MOBO requires strictly increasing decision bounds.")
        return cls(lower=lower, span=span)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.lower) / self.span

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * self.span + self.lower


@dataclass
class Predictor:
    models: Sequence[Any]
    x_scaler: Standardizer
    y_scaler: Standardizer
    device: Any
    joint: bool
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None
    # Offline rows the upstream solver starts from (None: all of them).
    search_rows: np.ndarray | None = None
    # Rows in the training split when it is not the whole offline dataset.
    fit_size: int | None = None
    # MultiHeadModel requires explicit objective indices, in dataset order.
    forward_objs: tuple[int, ...] | None = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = _matrix(x, "x")
        if self.encode_x is None:
            return self.predict_features(x)
        # Encode and predict in blocks to bound memory on the full test pool.
        return np.concatenate([
            self.predict_features(self.encode_x(x[start:start + 1024]))
            for start in range(0, len(x), 1024)
        ])

    def predict_features(self, x: np.ndarray) -> np.ndarray:
        """Predict from model inputs before scaling (logits on encoded tasks)."""

        import torch

        x_scaled = self.x_scaler.transform(x)
        tensor = torch.as_tensor(x_scaled, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            if self.forward_objs is not None:
                prediction = self.models[0](tensor, forward_objs=self.forward_objs)
            elif self.joint:
                prediction = self.models[0](tensor)
            else:
                prediction = torch.cat([model(tensor) for model in self.models], dim=1)
        return self.y_scaler.inverse(prediction.detach().cpu().numpy())


def _matrix(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty 2D array; got {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values.")
    return values


def ensure_import_paths() -> None:
    import sys

    from src.offline_moo_adapter import suppress_offline_moo_optional_warnings

    if not OFFLINE_MOO_ROOT.exists():
        raise FileNotFoundError(
            "external/offline-moo is missing. Run "
            "`git submodule update --init external/offline-moo`."
        )
    for path in (REPO_ROOT, OFFLINE_MOO_ROOT):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    suppress_offline_moo_optional_warnings()


def load_config(path: Path, shared_path: Path | None = None) -> dict[str, Any]:
    """Read the settings of the methods and add those of the experiment.

    The problems, sample sizes, seeds, search budget and output folders are
    shared by every method.  They come from ``shared_path``, by default
    ``experiments/config_official_pool.yaml``, and may not be repeated here.
    """

    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    apply_shared_settings(config, Path(path), shared_path)
    missing = [name for name in ("methods", "problems") if not config.get(name)]
    if missing:
        raise ValueError(f"Configuration is missing non-empty keys: {missing}.")
    unknown = sorted(set(config["methods"]) - set(BASELINE_NAMES))
    if unknown:
        raise ValueError(f"Unknown baseline names: {unknown}.")
    if str(config.get("dataset_source", "official_pool")) != "official_pool":
        raise ValueError(
            "DL/MOBO baselines currently require dataset_source=official_pool."
        )
    check_neural_config(config.get("neural") or {})
    for method in TRAINER_METHODS:
        check_trainer_config(method, config)
    check_mobo_config(config.get("mobo") or {})
    return config


def trainer_configs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Configuration blocks of the methods with their own upstream trainer."""

    return {block: config[block] for block, _ in TRAINER_METHODS.values()}


def check_neural_config(neural: dict[str, Any]) -> None:
    required = (*VALLINA_ALGORITHM_KEYS, *NEURAL_EXPERIMENT_KEYS)
    missing = [key for key in required if key not in neural]
    if missing:
        raise ValueError(f"Vallina configuration is missing keys: {missing}.")
    if neural["data_pruning"] and "data_preserved_ratio" not in neural:
        raise ValueError("neural.data_pruning needs neural.data_preserved_ratio.")
    if not 0.0 < float(neural["val_ratio"]) < 1.0:
        raise ValueError("neural.val_ratio must be in (0, 1).")


def check_trainer_config(method: str, config: dict[str, Any]) -> None:
    block, algorithm_keys = TRAINER_METHODS[method]
    settings = config.get(block) or {}
    required = [*algorithm_keys, *NEURAL_EXPERIMENT_KEYS]
    if block in BEST_ROWS_BLOCKS:
        required.append(BEST_ROWS_KEY)
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"{method} configuration ({block}) is missing keys: {missing}.")
    if not 0.0 < float(settings["data_preserved_ratio"]) <= 1.0:
        raise ValueError(f"{block}.data_preserved_ratio must be in (0, 1].")
    if not 0.0 < float(settings["val_ratio"]) < 1.0:
        raise ValueError(f"{block}.val_ratio must be in (0, 1).")
    if BEST_ROWS_KEY in settings and int(settings[BEST_ROWS_KEY]) < 1:
        raise ValueError(f"{block}.{BEST_ROWS_KEY} must be positive.")


def check_mobo_config(mobo: dict[str, Any]) -> None:
    required = (
        *MOBO_ALGORITHM_KEYS,
        "keep_upstream_normalization",
        "keep_upstream_categorical_kernel",
        MOBO_LOGITS_ROUTE_KEY,
        MOBO_TO_INTEGERS_KEY,
        FINAL_DESIGNS_KEY,
    )
    missing = [key for key in required if key not in mobo]
    if missing:
        raise ValueError(f"MOBO configuration is missing keys: {missing}.")
    invalid = [
        key for key in MOBO_ALGORITHM_KEYS
        if not (key in MOBO_GENERATION_KEYS and mobo[key] is None)
        and int(mobo[key]) < 1
    ]
    if invalid:
        raise ValueError(f"MOBO settings must be positive: {invalid}.")


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str):
    import torch

    requested = str(requested).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {requested!r}, but CUDA is unavailable.")
    return torch.device(requested)


def subset_hash(data: dict[str, np.ndarray]) -> str:
    indices = np.ascontiguousarray(data["offline_indices"], dtype=np.int64)
    return hashlib.sha256(indices.tobytes()).hexdigest()


def load_data(
    problem: str,
    training_size: int,
    offline_seed: int,
    all_training_sizes: Sequence[int],
    subset_cache_dir: Path,
):
    ensure_import_paths()
    from src.official_pool import load_official_subset

    return load_official_subset(
        cache_root=subset_cache_dir,
        problem_name=problem,
        sample_size=int(training_size),
        offline_seed=int(offline_seed),
        all_sample_sizes=tuple(int(value) for value in all_training_sizes),
        return_task=True,
    )


def fit_neural_predictor(
    method: str,
    data: dict[str, np.ndarray],
    neural_config: dict[str, Any],
    trainer_configs: dict[str, dict[str, Any]],
    model_seed: int,
    device,
    *,
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_x: bool = True,
    task_config: dict[str, Any] | None = None,
) -> Predictor:
    """Fit one of the DNN baselines with the upstream trainer class.

    ``trainer_configs`` holds the blocks of ``TRAINER_METHODS`` by block name.
    ``normalize_x`` and ``task_config`` follow the upstream task configuration
    (see ``official_neural.fit_official_predictor``).
    """

    from experiments.DL_MOBO_baseline.official_neural import fit_official_predictor

    method_config = (
        trainer_configs[TRAINER_METHODS[method][0]]
        if method in TRAINER_METHODS
        else neural_config
    )
    return fit_official_predictor(
        method, data, method_config, model_seed, device,
        encode_x=encode_x, normalize_x=normalize_x, task_config=task_config,
    )


@dataclass(frozen=True)
class SearchSpace:
    """Variables that NSGA-II searches on one task.

    ``lower`` and ``span`` describe the box that is mapped to ``[0, 1]``, the
    cube that upstream searches.  Both are ``None`` on the permutation tasks,
    whose designs are searched as they are (``normalize_xs: False`` in the
    upstream task files).  ``decode`` turns searched logits into designs on
    the MO-NAS and sequence tasks.  ``fill_with_designs`` says how an initial
    population is filled up when there are fewer offline rows than members:
    with the logits of the valid designs that every other method starts from,
    or, when it is false, with upstream's ``lhs`` rows of the cube.
    ``model_inputs`` turns a searched permutation into what the model receives
    during the search (``upstream_permutation_inputs``); ``None`` gives the
    model the permutation as it was trained.  ``upstream_final_designs``
    returns the searched designs as upstream evaluates them: decoded values
    are not moved into the bounds, and MO-Portfolio is not repaired again.
    """

    lower: np.ndarray | None = None
    span: np.ndarray | None = None
    decode: Callable[[np.ndarray], np.ndarray] | None = None
    fill_with_designs: bool = False
    model_inputs: Callable[[np.ndarray], np.ndarray] | None = None
    upstream_final_designs: bool = False


def aligned_to_integers(dataset, logits: np.ndarray, lower=None, upper=None) -> np.ndarray:
    """Invert upstream ``DiscreteDataset.to_logits`` position by position.

    ``to_logits`` adds a class and writes ``k`` columns for a position with
    ``k`` classes.  Upstream ``to_integers`` reads ``k - 1`` columns per
    position, so from the second position on it reads columns of other
    positions.  This function reads the ``k`` columns that belong to each
    position and applies the same rule (largest logit, the first class having
    logit zero).

    The ``k`` columns stand for the values 0 to ``k``, one more than the
    position has.  The value that no design takes is ``k`` where the values
    start at 0 and 0 where they start at 1, as on 14 positions of IN1K/MOP1
    to 3 and 10 of IN1K/MOP7 and 8.  ``lower`` and ``upper`` are the bounds
    of the positions; without them the values are taken to start at 0.
    """

    logits = np.asarray(logits, dtype=float)
    class_counts = [int(classes) for classes in dataset.num_classes_on_each_position]
    if lower is None:
        lower, upper = np.zeros(len(class_counts)), np.asarray(class_counts) - 1
    lower, upper = np.asarray(lower), np.asarray(upper)
    designs = []
    start = 0
    for position, classes in enumerate(class_counts):
        block = np.pad(logits[:, start:start + classes], [[0, 0], [1, 0]])
        designs.append(np.clip(np.argmax(block, axis=1), lower[position], upper[position]))
        start += classes
    if start != logits.shape[1]:
        raise ValueError(
            f"Logits have {logits.shape[1]} columns; the dataset describes {start}."
        )
    return np.stack(designs, axis=1).astype(np.int64)


def problem_bounds(task, encode_x=None):
    """Bounds of the searched variables that the official problem defines.

    Continuous designs have the problem's ``xl`` and ``xu``.  On a logits task
    the bounds are the smallest and the largest logit that ``to_logits`` gives
    to a design inside ``xl`` and ``xu``.
    """

    lower = np.asarray(task.problem.xl, dtype=float)
    upper = np.asarray(task.problem.xu, dtype=float)
    if encode_x is None:
        return lower, upper
    # Row k holds the k-th allowed value of every position, so the rows hold
    # every allowed value and their logits every entry a design can have.
    steps = np.arange(int((upper - lower).max()) + 1)[:, None]
    logits = np.asarray(encode_x(np.minimum(lower + steps, upper)), dtype=float)
    return logits.min(axis=0), logits.max(axis=0)


def dataset_bounds(task, encode_x=None):
    """Bounds that upstream searches: the min-max envelope of its dataset.

    ``DatasetBuilder.get_xy_min_max`` takes the statistics from the training
    and the test pool together, so the envelope does not depend on ``N`` or on
    the offline seed.
    """

    lower = upper = None
    for pool in (task.x, task.x_test):
        pool = np.asarray(pool)
        for start in range(0, len(pool), 4096):
            block = pool[start:start + 4096]
            block = np.asarray(
                block if encode_x is None else encode_x(block), dtype=float
            )
            low, high = block.min(axis=0), block.max(axis=0)
            lower = low if lower is None else np.minimum(lower, low)
            upper = high if upper is None else np.maximum(upper, high)
    return lower, upper


def upstream_permutation_inputs(task, x_offline) -> Callable[[np.ndarray], np.ndarray]:
    """Model inputs of upstream's surrogate problem on a permutation task.

    Upstream trains on the permutations as they are (``normalize_xs: False``),
    but ``_evaluate`` of its surrogate problems (end2end, multi_head and
    multiple_models ``surrogate_problem.py``) runs on every task

        x = self.task.denormalize_x(x, normalization_method="min-max")
        x = self.task.normalize_x(x)

    so the model receives ``((x * (x_max - x_min) + x_min) - mean) / std`` of
    a searched permutation ``x``.  ``x_min`` and ``x_max`` are those of
    ``DatasetBuilder.get_xy_min_max``, the envelope of the training and the
    test pool.  Mean and standard deviation are the z-score statistics of the
    dataset, here the offline rows, as for the designs of every other task.
    """

    from experiments.DL_MOBO_baseline.official_neural import upstream_z_score

    x_min, x_max = dataset_bounds(task)
    scaler = upstream_z_score(_matrix(x_offline, "x_offline"))

    def model_inputs(permutations):
        permutations = np.asarray(permutations, dtype=float)
        return scaler.transform(permutations * (x_max - x_min) + x_min)

    return model_inputs


def official_search_space(
    problem_name: str,
    task,
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    x_offline: np.ndarray | None = None,
    keep_upstream_to_integers: bool = False,
    keep_upstream_dataset_bounds: bool = False,
    keep_upstream_permutation_inputs: bool = False,
    keep_upstream_final_designs: bool = False,
) -> SearchSpace:
    """Return the NSGA-II search space of the neural baselines.

    NSGA-II searches ``[0, 1]`` as upstream does.  The cube is mapped to the
    bounds of the official problem, which every other method searches too.
    Upstream maps it to the min-max envelope of its dataset instead;
    ``keep_upstream_dataset_bounds`` selects that envelope.

    Searched logits are decoded position by position
    (``aligned_to_integers``); ``keep_upstream_to_integers`` selects upstream's
    ``to_integers``.  On a permutation task the model receives the permutation,
    as it was trained; ``keep_upstream_permutation_inputs`` gives it the inputs
    of upstream's surrogate problem, which needs the offline designs
    ``x_offline`` and reads the design range of upstream's whole dataset.

    The returned designs follow the rule of every method: a decoded value
    outside the bounds is moved to the nearest allowed value, and the designs
    of MO-Portfolio are repaired in raw units, so that their weights sum to
    one.  ``keep_upstream_final_designs`` returns them as upstream evaluates
    them, after ``denormalize_x`` and ``to_integers`` and without either step.
    """

    from src.discrete_benchmark import PERMUTATION_ASSETS

    if canonical_problem_name(problem_name) in PERMUTATION_ASSETS:
        if not keep_upstream_permutation_inputs:
            return SearchSpace()
        if x_offline is None:
            raise ValueError(
                "The upstream model inputs of a permutation task need the offline designs."
            )
        return SearchSpace(model_inputs=upstream_permutation_inputs(task, x_offline))
    bounds = dataset_bounds if keep_upstream_dataset_bounds else problem_bounds
    lower, upper = bounds(task, encode_x)
    # Upstream divides by ``x_max - x_min`` as it is; a constant column would
    # give NaN there.
    span = np.where(upper > lower, upper - lower, 1.0)
    decode = None
    if encode_x is not None:
        if keep_upstream_to_integers:
            decode = task.to_integers
        else:
            dataset = task.dataset
            lower_bound, upper_bound = task.problem.xl, task.problem.xu

            def decode(logits):
                return aligned_to_integers(dataset, logits, lower_bound, upper_bound)

    return SearchSpace(
        lower=lower, span=span, decode=decode,
        upstream_final_designs=bool(keep_upstream_final_designs),
        # The logits of a valid design lie inside the box of the problem
        # bounds.  The dataset envelope has no such guarantee, and upstream's
        # own fill-up is the lhs rows.
        fill_with_designs=encode_x is not None and not keep_upstream_dataset_bounds,
    )


def logits_encoder(task) -> Callable[[np.ndarray], np.ndarray]:
    """Designs of a logits task as one row of logits each."""

    from src.discrete_benchmark import integer_decisions

    def encode_x(x):
        logits = task.to_logits(integer_decisions(x))
        return logits.reshape(len(x), -1)

    return encode_x


def mobo_searches_logits(problem_name: str, mobo_config: dict[str, Any]) -> bool:
    """Whether MOBO-Vallina runs upstream's continuous solver on logits.

    ``MOBOVallina`` picks its solver from the task table of
    ``off_moo_bench/task_set.py``.  NASBench201Test, the only ``MONASLogits``
    task, is listed under ``CONTINUOUSTASKS`` there, so upstream assigns
    ``MOBOContinuous`` to it and ``MOBOSequence`` to every other MO-NAS task.
    ``keep_upstream_logits_route: false`` runs the solver of the other MO-NAS
    tasks on NASBench201Test too.
    """

    return (
        canonical_problem_name(problem_name) == "nasbench201test"
        and bool(mobo_config.get(MOBO_LOGITS_ROUTE_KEY, True))
    )


def fit_mobo_predictor(
    data, mobo_config, model_seed, device, task, output_size, encode_x=None
):
    """Fit the GP of upstream ``MOBOContinuous`` on the offline dataset.

    With ``encode_x`` the GP is fitted on the logits of the designs, which is
    what upstream's ``experiment.py`` hands to the solver on a ``to_logits``
    task.  Upstream stops on NASBench201Test before the solver runs: its
    dataset class rejects a keyword, ``experiment.py`` unpacks the
    two-dimensional logits into three sizes, and ``MOBOContinuous`` cannot
    write the six bounds of the task into the bounds of the logits.  The
    repairs here: the logits stay one row per design, and every logit column
    gets the bounds that upstream's problem has in each of its six entries,
    0 and 1.
    """

    from experiments.DL_MOBO_baseline import official_mobo

    if encode_x is not None:
        lower, upper = problem_bounds(task, encode_x)
        predictor = official_mobo.fit_mobo_predictor(
            {**data, "X_train": encode_x(data["X_train"])},
            mobo_config,
            model_seed,
            device,
            lower,
            upper,
            task.nadir_point,
            output_size,
            dataset_range=(
                dataset_bounds(task, encode_x)
                if mobo_config["keep_upstream_normalization"] else None
            ),
            task_bounds=(np.zeros_like(lower), np.ones_like(upper)),
        )
        predictor.encode = encode_x
        return predictor
    return official_mobo.fit_mobo_predictor(
        data,
        mobo_config,
        model_seed,
        device,
        task.problem.xl,
        task.problem.xu,
        task.nadir_point,
        output_size,
        # The range of upstream's dataset does not depend on N or the seed.
        dataset_range=(
            dataset_bounds(task) if mobo_config["keep_upstream_normalization"] else None
        ),
    )


def optimize_neural(
    predictor: Predictor,
    task,
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_gen: int,
    pop_size: int,
    opt_seed: int,
    space: SearchSpace,
    generation_designs: dict[int, np.ndarray] | None = None,
):
    """Search the surrogate as upstream ``MOEASolver`` does.

    The calls are those of ``end2end/experiment.py`` and
    ``multiple_models/experiment.py``: the initial population holds the rows
    that upstream passes to the solver in Pareto-front order (the kept rows
    under data pruning), a shortage is filled as ``SearchSpace`` describes,
    NSGA-II eliminates duplicates, and a final population below ``pop_size``
    is filled up by repeating rows.  Continuous designs and logits are
    searched in ``[0, 1]`` of the box of ``space`` with pymoo's default
    operators; permutations are searched as they are with upstream's order
    crossover, inversion mutation and start-from-zero repair, and the model
    scores them from ``space.model_inputs`` when the space has one.

    A dict passed as ``generation_designs`` receives the population of
    generations 1, 10, 20, ... as designs of the task, for scoring after the
    run.  The search only copies them.  A recorded population that duplicate
    elimination left below ``pop_size`` is kept as it is; only the returned
    final population is filled up.
    """

    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair

    from src.official_initialization import (
        nds_order,
        official_initial_population,
        upstream_lhs,
    )
    from src.offline_moo_adapter import (
        get_offline_moo_repair,
        repair_offline_moo_decisions,
    )

    true_problem = task.problem
    if predictor.search_rows is not None:
        x_train = x_train[predictor.search_rows]
        y_train = y_train[predictor.search_rows]
    x_train = _matrix(x_train, "x_train")
    y_train = _matrix(y_train, "y_train")
    pop_size = int(pop_size)
    if pop_size < 2:
        raise ValueError("pop_size must be at least 2.")

    if space.lower is None:
        from src.discrete_benchmark import discrete_nsga2_operators, integer_decisions

        initial = integer_decisions(
            official_initial_population(
                true_problem, x_train, y_train, pop_size, opt_seed
            )
        )
        operators = discrete_nsga2_operators(true_problem)
        n_var = int(true_problem.n_var)
        lower_bound = np.asarray(true_problem.xl, dtype=float)
        upper_bound = np.asarray(true_problem.xu, dtype=float)
        if space.model_inputs is None:
            predict = predictor.predict
        else:

            def predict(permutations):
                return predictor.predict_features(space.model_inputs(permutations))

    else:
        # The same designs as ``official_initial_population``, in the searched
        # variables.  On a continuous task upstream's lhs rows are rows of
        # the cube.  lhs rows of a logits cube would decode to other designs
        # than the valid designs that the other methods are filled up with,
        # so there the shared designs are encoded.
        if space.fill_with_designs:
            features = official_initial_population(
                true_problem, x_train, y_train, pop_size, opt_seed
            )
        else:
            features = x_train[nds_order(y_train, pop_size)]
        if predictor.encode_x is not None:
            features = predictor.encode_x(features)
        initial = (np.asarray(features, dtype=float) - space.lower) / space.span
        shortage = pop_size - len(initial)
        if shortage > 0:
            extra = upstream_lhs(initial.shape[1], shortage, opt_seed)
            initial = np.vstack((initial, extra))
        operators = {}
        if get_offline_moo_repair(true_problem) is not None:

            class UnitRepair(Repair):
                # Upstream applies the task repair to the normalized designs.
                def _do(self, problem, x, **kwargs):
                    return repair_offline_moo_decisions(true_problem, x)

            operators["repair"] = UnitRepair()
        n_var = int(initial.shape[1])
        lower_bound, upper_bound = 0.0, 1.0

        def predict(unit):
            return predictor.predict_features(space.lower + unit * space.span)

    class SurrogateProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=n_var, n_obj=int(true_problem.n_obj),
                xl=lower_bound, xu=upper_bound,
            )

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = predict(x)

    recorder = None
    if generation_designs is not None:
        from src.generation_history import PopulationSnapshots, history_generations

        recorder = PopulationSnapshots(history_generations(n_gen))
    population, evaluations = _run_nsga2(
        SurrogateProblem(), initial, operators, n_gen, opt_seed,
        eliminate_duplicates=True, fill_population=True, callback=recorder,
    )

    def to_designs(searched):
        if space.lower is None:
            return np.asarray(searched, dtype=float)
        designs = space.lower + np.asarray(searched, dtype=float) * space.span
        if space.decode is not None:
            designs = np.asarray(space.decode(designs.astype(np.float32)))
            if not space.upstream_final_designs:
                from src.discrete_benchmark import project_discrete_decisions

                designs = project_discrete_decisions(true_problem, designs)
        else:
            designs = repair_offline_moo_decisions(
                true_problem, designs, portfolio=not space.upstream_final_designs
            )
        return np.asarray(designs, dtype=float)

    final_designs = to_designs(population)
    if recorder is not None:
        for generation, snapshot in recorder.snapshots.items():
            generation_designs[generation] = to_designs(snapshot["X"])
    return final_designs, evaluations


def _run_nsga2(
    problem,
    initial,
    operators,
    n_gen,
    opt_seed,
    *,
    eliminate_duplicates,
    fill_population=False,
    callback=None,
):
    """Run pymoo's NSGA-II from ``initial`` and return its final population.

    ``callback`` is a pymoo callback that observes the generations, such as
    the recorder of ``src.generation_history``.
    """

    set_seed(opt_seed)
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize

    pop_size = len(initial)
    algorithm = NSGA2(
        pop_size=int(pop_size),
        sampling=initial,
        eliminate_duplicates=bool(eliminate_duplicates),
        **operators,
    )
    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", int(n_gen)),
        seed=int(opt_seed),
        verbose=False,
        save_history=False,
        **({} if callback is None else {"callback": callback}),
    )
    candidates = result.algorithm.pop.get("X")
    evaluations = int(result.algorithm.evaluator.n_eval)
    expected_evaluations = int(n_gen) * int(pop_size)
    # Removed duplicates are not evaluated, so the budget is an upper bound then.
    if evaluations > expected_evaluations or (
        not eliminate_duplicates and evaluations != expected_evaluations
    ):
        raise RuntimeError(f"Expected {expected_evaluations} surrogate evaluations, got {evaluations}.")
    if fill_population and len(candidates) < pop_size:
        # MOEASolver.solve: "fill the solution in case less than batch size".
        indices = np.concatenate(
            [
                np.arange(len(candidates)),
                np.random.choice(np.arange(len(candidates)), pop_size - len(candidates)),
            ]
        )
        candidates = np.array(candidates)[indices]
    return candidates, evaluations


def _optimize_surrogate_nsga2(predict, true_problem, initial, n_gen, opt_seed):
    """NSGA-II on integer designs, as upstream MOBO runs it on discrete tasks."""

    from pymoo.core.problem import Problem

    from src.discrete_benchmark import discrete_nsga2_operators, integer_decisions

    class SurrogateProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=int(true_problem.n_var),
                n_obj=int(true_problem.n_obj),
                xl=np.asarray(true_problem.xl, dtype=float),
                xu=np.asarray(true_problem.xu, dtype=float),
            )

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = predict(x)

    candidates, evaluations = _run_nsga2(
        SurrogateProblem(), integer_decisions(initial),
        discrete_nsga2_operators(true_problem), n_gen, opt_seed,
        eliminate_duplicates=True,
    )
    return np.asarray(candidates, dtype=float), evaluations


def discrete_mobo_generations(
    problem_name: str, mobo_config: dict[str, Any], n_gen: int
) -> int:
    """Generations of the NSGA-II that MOBO runs on a discrete task.

    ``n_gen``, the generations of every NSGA-II of the run, unless the
    configuration gives a number of its own (upstream: 200).
    """

    from src.discrete_benchmark import PERMUTATION_ASSETS

    key = "permutation_n_gen" if problem_name in PERMUTATION_ASSETS else "sequence_n_gen"
    configured = mobo_config.get(key)
    return int(n_gen if configured is None else configured)


def _optimize_discrete_mobo(predictor, problem, pop_size, n_gen, opt_seed):
    from src.discrete_benchmark import sample_discrete_decisions

    initial = sample_discrete_decisions(problem, pop_size, np.random.default_rng(opt_seed))
    return _optimize_surrogate_nsga2(
        predictor.lower_confidence_bound, problem, initial, n_gen, opt_seed,
    )


def optimize_mobo(
    predictor, task, opt_seed: int, keep_upstream_final_designs=False,
    keep_upstream_to_integers=False,
):
    """One run of upstream ``MOBOContinuous`` for one optimization seed.

    On a logits task the candidates are logits.  They are decoded position by
    position (``aligned_to_integers``); ``keep_upstream_to_integers`` calls
    ``task.to_integers`` as upstream's ``experiment.py`` does.  The returned
    designs follow the rule of every method: decoded values lie inside the
    bounds and MO-Portfolio is repaired.  ``keep_upstream_final_designs``
    returns them as upstream evaluates them, without either step.
    """

    from experiments.DL_MOBO_baseline import official_mobo
    from src.offline_moo_adapter import repair_offline_moo_decisions

    candidates = official_mobo.optimize_mobo(predictor, opt_seed)
    if predictor.encode is not None:
        logits = candidates.astype(np.float32)
        if keep_upstream_to_integers:
            candidates = np.asarray(task.to_integers(logits))
        else:
            candidates = aligned_to_integers(
                task.dataset, logits, task.problem.xl, task.problem.xu
            )
        if not keep_upstream_final_designs:
            from src.discrete_benchmark import project_discrete_decisions

            candidates = project_discrete_decisions(task.problem, candidates)
    else:
        candidates = repair_offline_moo_decisions(
            task.problem, candidates, portfolio=not keep_upstream_final_designs
        )
    # The acquisition function is optimized by L-BFGS-B, so the NSGA-II
    # surrogate evaluation count is not defined for this method.
    return np.asarray(candidates, dtype=float), float("nan")


def evaluate_candidates(
    problem_name: str,
    task,
    predictor,
    data: dict[str, np.ndarray],
    candidates: np.ndarray,
    upstream_final_designs: bool = False,
):
    """Evaluate the returned designs.

    With ``upstream_final_designs`` an architecture that upstream's
    ``to_integers`` decoded outside the bounds goes to the oracle as it is
    (``oracle_judges_bounds``); otherwise such a design is an error.
    """

    from src.discrete_benchmark import oracle_judges_bounds
    from src.metrics import candidate_metric_context, evaluate_final_candidates

    metrics = candidate_metric_context(
        problem_name, task.problem, data["metric_reference_values"],
    )
    # The predictor is asked at the designs that are evaluated: the clamped
    # ones, without the rows that upstream drops for a non-finite design.
    with oracle_judges_bounds(task.problem) if upstream_final_designs else contextlib.nullcontext():
        evaluation = evaluate_final_candidates(
            task.problem, candidates, metrics, surrogate_predict=predictor.predict,
        )
    if not len(evaluation["candidates"]):
        raise RuntimeError("No finite feasible candidates remained after true evaluation.")
    return evaluation


def _generation_metrics(generation_designs, evaluate, final_generation, final_evaluation):
    """JSON of the metrics of the recorded generations of one search.

    ``evaluate(designs)`` scores a population like the final one.  The last
    generation is the final population, whose evaluation is passed in.
    """

    from src.generation_history import collect_history, history_to_json
    from src.metrics import HV_COLUMNS

    def values(evaluation):
        return {
            "MSEsur_real": evaluation["MSEsur_real"],
            **{name: evaluation[name] for name in HV_COLUMNS},
            "solution_count": int(len(evaluation["candidates"])),
        }

    history = collect_history(
        generation_designs,
        lambda designs: values(evaluate(designs)),
        known={int(final_generation): values(final_evaluation)},
    )
    return history_to_json(history)


def test_mse(predictor, data: dict[str, np.ndarray]) -> float:
    from src.metrics import error_or_nan, mse_or_nan

    # An invalid error (NaN) does not stop the run: see ``error_or_nan``.
    return error_or_nan(
        lambda: mse_or_nan(data["y_test"], predictor.predict(data["X_test"])), "MSEpre"
    )


def result_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row[name]
        for name in (
            "protocol_version",
            "configuration_hash",
            "problem",
            "method",
            "training_size",
            "offline_seed",
            "opt_seed",
            "configured_n_gen",
            "configured_pop_size",
        )
    )


def current_protocol_version(method, problem):
    from src.problem_specs import problem_search_protocol

    version = f"{PROTOCOL_VERSION}+{METHOD_REVISIONS[method]}"
    from src.discrete_benchmark import PERMUTATION_ASSETS

    # Revision 3 covers MOBO and every categorical (sequence or architecture) task.
    uses_new_discrete_protocol = method == "MOBO-Vallina" or canonical_problem_name(problem) not in PERMUTATION_ASSETS
    discrete_revision = 3 if uses_new_discrete_protocol else 2
    return problem_search_protocol(version, problem, re22_revision=2, discrete_revision=discrete_revision)


def method_configuration_hash(
    method: str,
    neural_config: dict[str, Any],
    trainer_configs: dict[str, dict[str, Any]],
    mobo_config: dict[str, Any],
    search_config: dict[str, Any] | None = None,
) -> str:
    """Return the run identity hash for one DL/MOBO method."""

    vallina = method in VALLINA_NAMES
    block = TRAINER_METHODS[method][0] if method in TRAINER_METHODS else None
    relevant_config = {
        "method": method,
        "neural": neural_config if vallina else None,
        "com": trainer_configs["com"] if block == "com" else None,
        "mobo": mobo_config if method == "MOBO-Vallina" else None,
        "search": (
            None if method == "MOBO-Vallina"
            else {**DEFAULT_SEARCH_CONFIG, **(search_config or {})}
        ),
    }
    # The methods added later have their own entry, so that the hashes of the
    # earlier methods stay as they were.
    if block not in (None, "com"):
        relevant_config[block] = trainer_configs[block]
    return hashlib.sha256(
        json.dumps(relevant_config, sort_keys=True).encode("utf-8")
    ).hexdigest()


def read_success_keys(path: Path) -> set[tuple[Any, ...]]:
    from experiments.result_recording import candidate_archive_exists, run_directory
    from src.metrics import evaluation_references_are_current

    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "success":
                continue
            if not evaluation_references_are_current(row):
                continue
            if (
                row["problem"] in DISCRETE_BENCHMARK_PROBLEMS
                and not candidate_archive_exists(run_directory(path), row)
            ):
                continue
            for name in (
                "training_size",
                "offline_seed",
                "opt_seed",
                "configured_n_gen",
                "configured_pop_size",
            ):
                row[name] = int(row[name])
            keys.add(result_key(row))
    return keys


def append_row(path: Path, row: dict[str, Any]) -> None:
    from experiments.result_recording import append_csv_rows

    append_csv_rows(path, RESULT_FIELDS, [row])


def _base_row(
    problem: str,
    method: str,
    training_size: int,
    offline_seed: int,
    opt_seed: int,
    data: dict[str, np.ndarray],
    n_gen: int,
    pop_size: int,
    configuration_hash: str,
) -> dict[str, Any]:
    return {
        "problem": problem,
        "method": method,
        "dataset_source": "official_pool",
        "protocol_version": current_protocol_version(method, problem),
        "configuration_hash": configuration_hash,
        "training_size": int(training_size),
        "offline_sample_size": int(training_size),
        "fit_size": int(len(data["X_train"])),
        "test_size": int(len(data["X_test"])),
        "offline_seed": int(offline_seed),
        "model_seed": int(offline_seed),
        "opt_seed": int(opt_seed),
        "subset_indices_hash": subset_hash(data),
        "configured_n_gen": int(n_gen),
        "configured_pop_size": int(pop_size),
        "status": "failed",
        "error_message": "",
    }


def run_group(
    *,
    method: str,
    problem: str,
    training_size: int,
    offline_seed: int,
    opt_seeds: Iterable[int],
    all_training_sizes: Sequence[int],
    subset_cache_dir: Path,
    output_dir: Path,
    n_gen: int,
    pop_size: int,
    neural_config: dict[str, Any],
    trainer_configs: dict[str, dict[str, Any]],
    mobo_config: dict[str, Any],
    device_name: str,
    completed: set[tuple[Any, ...]],
    on_result: Callable[[dict[str, Any]], None] | None = None,
    search_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Fit once and emit each finished seed before starting the next one.

    The optional sink must return only after the row has been persisted. It is
    deliberately outside optimization exception handling: a failed write must
    stop the group, not turn a valid optimization into an algorithm failure.
    """
    ensure_import_paths()
    problem = canonical_problem_name(problem)
    task, data = load_data(
        problem,
        training_size,
        offline_seed,
        all_training_sizes,
        subset_cache_dir,
    )
    search_config = {**DEFAULT_SEARCH_CONFIG, **(search_config or {})}
    configuration_hash = method_configuration_hash(
        method, neural_config, trainer_configs, mobo_config, search_config
    )
    pending = []
    for opt_seed in opt_seeds:
        probe = _base_row(
            problem,
            method,
            training_size,
            offline_seed,
            int(opt_seed),
            data,
            n_gen,
            pop_size,
            configuration_hash,
        )
        if result_key(probe) not in completed:
            pending.append(int(opt_seed))
    if not pending:
        return []

    discrete = problem in DISCRETE_BENCHMARK_PROBLEMS
    logits_mobo = method == "MOBO-Vallina" and mobo_searches_logits(problem, mobo_config)
    upstream_final_designs = bool(
        (mobo_config if method == "MOBO-Vallina" else search_config).get(
            FINAL_DESIGNS_KEY, False
        )
    )
    device = resolve_device(device_name)
    training_started = time.perf_counter()
    try:
        if logits_mobo:
            predictor = fit_mobo_predictor(
                data, mobo_config, offline_seed, device, task, pop_size,
                encode_x=logits_encoder(task),
            )
        elif method == "MOBO-Vallina" and discrete:
            from experiments.DL_MOBO_baseline.discrete_mobo import fit_discrete_mobo_predictor

            predictor = fit_discrete_mobo_predictor(
                problem, data, mobo_config, offline_seed, device, query_rows=pop_size,
            )
        elif method == "MOBO-Vallina":
            predictor = fit_mobo_predictor(
                data, mobo_config, offline_seed, device, task, pop_size
            )
        else:
            encode_x = None
            if discrete and task.is_discrete:
                encode_x = logits_encoder(task)

            from experiments.DL_MOBO_baseline.official_neural import upstream_task_config
            from src.discrete_benchmark import PERMUTATION_ASSETS

            predictor = fit_neural_predictor(
                method,
                data,
                neural_config,
                trainer_configs,
                offline_seed,
                device,
                encode_x=encode_x,
                # normalize_xs is False in the upstream permutation task files.
                normalize_x=problem not in PERMUTATION_ASSETS,
                task_config=upstream_task_config(problem),
            )
            space = official_search_space(
                problem, task, encode_x,
                x_offline=data["X_train"],
                keep_upstream_to_integers=bool(
                    search_config["keep_upstream_to_integers"]
                ),
                keep_upstream_dataset_bounds=bool(
                    search_config["keep_upstream_dataset_bounds"]
                ),
                keep_upstream_permutation_inputs=bool(
                    search_config["keep_upstream_permutation_inputs"]
                ),
                keep_upstream_final_designs=upstream_final_designs,
            )
        training_time = time.perf_counter() - training_started
        mse_pre = test_mse(predictor, data)
    except Exception as error:
        training_time = time.perf_counter() - training_started
        failed_rows = []
        for opt_seed in pending:
            row = _base_row(
                problem,
                method,
                training_size,
                offline_seed,
                opt_seed,
                data,
                n_gen,
                pop_size,
                configuration_hash,
            )
            row["runtime_surrogate_training"] = training_time
            row["error_message"] = f"{type(error).__name__}: {error}"
            if on_result is not None:
                on_result(row)
            failed_rows.append(row)
        return failed_rows

    rows = []
    for opt_seed in pending:
        row = _base_row(
            problem,
            method,
            training_size,
            offline_seed,
            opt_seed,
            data,
            n_gen,
            pop_size,
            configuration_hash,
        )
        if method == "MOBO-Vallina":
            row["fit_size"] = int(len(predictor.baseline_x))
        elif getattr(predictor, "fit_size", None) is not None:
            row["fit_size"] = int(predictor.fit_size)
        row["runtime_surrogate_training"] = training_time
        row["MSEpre"] = mse_pre
        # Populations of the recorded generations of an NSGA-II search.
        generation_designs = {}
        evaluation = None
        optimization_started = time.perf_counter()
        try:
            if method == "MOBO-Vallina" and discrete and not logits_mobo:
                generation_count = discrete_mobo_generations(problem, mobo_config, n_gen)
                candidates, evaluation_count = _optimize_discrete_mobo(
                    predictor, task.problem, pop_size, generation_count, opt_seed,
                )
            elif method == "MOBO-Vallina":
                candidates, evaluation_count = optimize_mobo(
                    predictor, task, opt_seed,
                    keep_upstream_final_designs=upstream_final_designs,
                    keep_upstream_to_integers=bool(
                        mobo_config.get(MOBO_TO_INTEGERS_KEY, False)
                    ),
                )
                generation_count = 1
            else:
                candidates, evaluation_count = optimize_neural(
                    predictor,
                    task,
                    data["X_train"],
                    data["y_train"],
                    n_gen,
                    pop_size,
                    opt_seed,
                    space,
                    generation_designs=generation_designs,
                )
                generation_count = n_gen
            evaluation = evaluate_candidates(
                problem, task, predictor, data, candidates, upstream_final_designs
            )
            candidate_dir = output_dir / "candidates" / method
            candidate_dir.mkdir(parents=True, exist_ok=True)
            candidate_id = uuid.uuid4().hex
            candidate_path = candidate_dir / (
                f"{problem}_N{training_size}_offline{offline_seed}_opt{opt_seed}_{candidate_id}.npz"
            )
            np.savez_compressed(
                candidate_path,
                X=evaluation["candidates"],
                F_surrogate=evaluation["surrogate_y"],
                F_real=evaluation["real_y"],
            )
            row.update(
                {
                    "MSEsur_real": evaluation["MSEsur_real"],
                    "HVreal": evaluation["HVreal"],
                    "HVreal_75th": evaluation["HVreal_75th"],
                    "HVreal_50th": evaluation["HVreal_50th"],
                    "objective_min": json.dumps(
                        evaluation["objective_min"].tolist()
                    ),
                    "objective_max": json.dumps(
                        evaluation["objective_max"].tolist()
                    ),
                    "hv_reference_point_normalized": json.dumps(
                        evaluation["normalized_ref"].tolist()
                    ),
                    "submitted_solution_count": int(len(candidates)),
                    "number_of_feasible_solutions": int(
                        len(evaluation["candidates"])
                    ),
                    "optimizer_generation_count": int(generation_count),
                    "surrogate_evaluation_count": (
                        int(evaluation_count)
                        if np.isfinite(evaluation_count)
                        else np.nan
                    ),
                    "candidate_file": str(candidate_path.relative_to(output_dir)),
                    "status": "success",
                }
            )
        except Exception as error:
            row["error_message"] = f"{type(error).__name__}: {error}"
        row["runtime_optimization"] = time.perf_counter() - optimization_started
        if row["status"] == "success" and generation_designs:
            # Scored after the run, outside the measured optimization time.
            row["generation_metrics"] = _generation_metrics(
                generation_designs,
                lambda designs: evaluate_candidates(
                    problem, task, predictor, data, designs, upstream_final_designs
                ),
                generation_count,
                evaluation,
            )
        if on_result is not None:
            on_result(row)
        rows.append(row)
    return rows
