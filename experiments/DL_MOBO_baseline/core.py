"""Reproducible adapters for five baselines from lamda-bbo/offline-moo.

The upstream experiment entry points mix data loading, tracking, model fitting,
optimization, and evaluation.  This module keeps the algorithms but plugs them
into this repository's paired official-pool protocol.  The four DNN baselines
are trained by the upstream trainer classes (``official_neural.py``) and
searched as upstream ``MOEASolver`` does; MOBO-Vallina runs the upstream
classes (``official_mobo.py``, ``discrete_mobo.py``).  Heavy optional imports
are intentionally lazy so ``run.py --dry-run`` works before the DL environment
is installed.
"""

from __future__ import annotations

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
# Constants written in upstream ``end2end/experiment.py`` and
# ``multiple_models/experiment.py``.
NEURAL_EXPERIMENT_KEYS = ("hidden_size", "val_ratio")
# Keys of upstream ``configs/algorithm/MOBO-Vallina.yaml``.
MOBO_ALGORITHM_KEYS = ("train_gp_data_size", "permutation_n_gen", "sequence_n_gen")
# Revisions of the methods; a change invalidates the saved rows of a method.
METHOD_REVISIONS = {
    **dict.fromkeys(VALLINA_NAMES, "upstream_vallina_v1"),
    "MultipleModels-COM": "com_unpruned_90_10_v1",
    "MOBO-Vallina": "upstream_mobo_v1",
}
DEFAULT_SEARCH_CONFIG = {"keep_upstream_to_integers": False}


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


def load_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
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
    check_com_config(config.get("com") or {})
    check_mobo_config(config.get("mobo") or {})
    return config


def check_neural_config(neural: dict[str, Any]) -> None:
    required = (*VALLINA_ALGORITHM_KEYS, *NEURAL_EXPERIMENT_KEYS)
    missing = [key for key in required if key not in neural]
    if missing:
        raise ValueError(f"Vallina configuration is missing keys: {missing}.")
    if neural["data_pruning"] and "data_preserved_ratio" not in neural:
        raise ValueError("neural.data_pruning needs neural.data_preserved_ratio.")
    if not 0.0 < float(neural["val_ratio"]) < 1.0:
        raise ValueError("neural.val_ratio must be in (0, 1).")


def check_com_config(com: dict[str, Any]) -> None:
    missing = [
        key for key in (*COM_ALGORITHM_KEYS, *NEURAL_EXPERIMENT_KEYS) if key not in com
    ]
    if missing:
        raise ValueError(f"COM configuration is missing keys: {missing}.")
    if not 0.0 < float(com["data_preserved_ratio"]) <= 1.0:
        raise ValueError("com.data_preserved_ratio must be in (0, 1].")
    if not 0.0 < float(com["val_ratio"]) < 1.0:
        raise ValueError("com.val_ratio must be in (0, 1).")


def check_mobo_config(mobo: dict[str, Any]) -> None:
    required = (*MOBO_ALGORITHM_KEYS, "keep_upstream_normalization")
    missing = [key for key in required if key not in mobo]
    if missing:
        raise ValueError(f"MOBO configuration is missing keys: {missing}.")
    invalid = [key for key in MOBO_ALGORITHM_KEYS if int(mobo[key]) < 1]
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
    com_config: dict[str, Any],
    model_seed: int,
    device,
    *,
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_x: bool = True,
) -> Predictor:
    """Fit one of the four DNN baselines with the upstream trainer class.

    ``normalize_x`` follows the upstream task configuration (see
    ``official_neural.fit_official_predictor``).
    """

    from experiments.DL_MOBO_baseline.official_neural import fit_official_predictor

    method_config = com_config if method == "MultipleModels-COM" else neural_config
    return fit_official_predictor(
        method, data, method_config, model_seed, device,
        encode_x=encode_x, normalize_x=normalize_x,
    )


@dataclass(frozen=True)
class SearchSpace:
    """Variables that upstream's NSGA-II searches on one task.

    ``lower`` and ``span`` describe the min-max envelope of the official
    dataset, which upstream maps to ``[0, 1]``.  Both are ``None`` on the
    permutation tasks, whose designs are searched as they are
    (``normalize_xs: False`` in the upstream task files).  ``decode`` turns
    searched logits into designs on the MO-NAS and sequence tasks.
    """

    lower: np.ndarray | None = None
    span: np.ndarray | None = None
    decode: Callable[[np.ndarray], np.ndarray] | None = None


def aligned_to_integers(dataset, logits: np.ndarray) -> np.ndarray:
    """Invert upstream ``DiscreteDataset.to_logits`` position by position.

    ``to_logits`` adds a dummy class and writes ``k`` columns for a position
    with ``k`` classes.  Upstream ``to_integers`` reads ``k - 1`` columns per
    position, so from the second position on it reads columns of other
    positions.  This function reads the ``k`` columns that belong to each
    position and applies the same rule (largest logit, the first class having
    logit zero).
    """

    logits = np.asarray(logits, dtype=float)
    designs = []
    start = 0
    for classes in dataset.num_classes_on_each_position:
        classes = int(classes)
        block = np.pad(logits[:, start:start + classes], [[0, 0], [1, 0]])
        # The dummy class is not a design value.
        designs.append(np.minimum(np.argmax(block, axis=1), classes - 1))
        start += classes
    if start != logits.shape[1]:
        raise ValueError(
            f"Logits have {logits.shape[1]} columns; the dataset describes {start}."
        )
    return np.stack(designs, axis=1).astype(np.int64)


def official_search_space(
    problem_name: str,
    task,
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    keep_upstream_to_integers: bool = False,
) -> SearchSpace:
    """Return the upstream neural baselines' NSGA-II search space.

    Upstream searches ``[0, 1]`` and maps it through the min-max statistics of
    its dataset, which ``DatasetBuilder.get_xy_min_max`` takes from the
    training and the test pool together.  The same pools give the envelope
    here, so the box does not depend on ``N`` or on the offline seed.
    """

    from src.discrete_benchmark import PERMUTATION_ASSETS

    if canonical_problem_name(problem_name) in PERMUTATION_ASSETS:
        return SearchSpace()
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
    # Upstream divides by ``x_max - x_min`` as it is; a constant column would
    # give NaN there.  The official pools hold no constant column.
    span = np.where(upper > lower, upper - lower, 1.0)
    decode = None
    if encode_x is not None:
        if keep_upstream_to_integers:
            decode = task.to_integers
        else:
            dataset = task.dataset

            def decode(logits):
                return aligned_to_integers(dataset, logits)

    return SearchSpace(lower=lower, span=span, decode=decode)


def fit_mobo_predictor(data, mobo_config, model_seed, device, task, output_size):
    """Fit the GP of upstream ``MOBOContinuous`` on the offline dataset."""

    from experiments.DL_MOBO_baseline import official_mobo

    return official_mobo.fit_mobo_predictor(
        data,
        mobo_config,
        model_seed,
        device,
        task.problem.xl,
        task.problem.xu,
        task.nadir_point,
        output_size,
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
):
    """Search the surrogate as upstream ``MOEASolver`` does.

    The calls are those of ``end2end/experiment.py`` and
    ``multiple_models/experiment.py``: the initial population holds the rows
    that upstream passes to the solver in Pareto-front order (the kept rows
    under data pruning), a shortage is filled by upstream's ``lhs`` function,
    NSGA-II eliminates duplicates, and a final population below ``pop_size``
    is filled up by repeating rows.  Continuous designs and logits are
    searched in ``[0, 1]`` of the dataset min-max envelope with pymoo's
    default operators; permutations are searched as they are with upstream's
    order crossover, inversion mutation and start-from-zero repair.
    """

    from pymoo.core.problem import Problem
    from pymoo.core.repair import Repair
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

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
    order = np.concatenate(NonDominatedSorting().do(y_train))[:pop_size]
    shortage = pop_size - len(order)

    if space.lower is None:
        from src.discrete_benchmark import (
            discrete_nsga2_operators,
            integer_decisions,
            sample_discrete_decisions,
        )

        initial = integer_decisions(x_train[order])
        if shortage > 0:
            # Upstream's lhs returns real numbers, which are not permutations.
            extra = sample_discrete_decisions(
                true_problem, shortage, np.random.default_rng(opt_seed)
            )
            initial = np.vstack((initial, extra))
        operators = discrete_nsga2_operators(true_problem)
        n_var = int(true_problem.n_var)
        lower_bound = np.asarray(true_problem.xl, dtype=float)
        upper_bound = np.asarray(true_problem.xu, dtype=float)
        predict = predictor.predict
    else:
        features = x_train[order]
        if predictor.encode_x is not None:
            features = predictor.encode_x(features)
        initial = (np.asarray(features, dtype=float) - space.lower) / space.span
        if shortage > 0:
            ensure_import_paths()
            from off_moo_baselines.mo_solver.external import lhs as upstream_lhs

            saved_state = np.random.get_state()
            np.random.seed(int(opt_seed))
            try:
                extra = upstream_lhs(initial.shape[1], shortage)
            finally:
                np.random.set_state(saved_state)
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

    population, evaluations = _run_nsga2(
        SurrogateProblem(), initial, operators, n_gen, opt_seed,
        eliminate_duplicates=True, fill_population=True,
    )
    if space.lower is None:
        return np.asarray(population, dtype=float), evaluations
    designs = space.lower + np.asarray(population, dtype=float) * space.span
    if space.decode is not None:
        from src.discrete_benchmark import project_discrete_decisions

        designs = project_discrete_decisions(
            true_problem, np.asarray(space.decode(designs.astype(np.float32)))
        )
    else:
        designs = repair_offline_moo_decisions(true_problem, designs)
    return np.asarray(designs, dtype=float), evaluations


def _run_nsga2(
    problem,
    initial,
    operators,
    n_gen,
    opt_seed,
    *,
    eliminate_duplicates,
    fill_population=False,
):
    """Run pymoo's NSGA-II from ``initial`` and return its final population."""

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


def discrete_mobo_generations(problem_name: str, mobo_config: dict[str, Any]) -> int:
    """Generations of the NSGA-II that upstream MOBO runs on a discrete task."""

    from src.discrete_benchmark import PERMUTATION_ASSETS

    key = "permutation_n_gen" if problem_name in PERMUTATION_ASSETS else "sequence_n_gen"
    return int(mobo_config[key])


def _optimize_discrete_mobo(predictor, problem, pop_size, n_gen, opt_seed):
    from src.discrete_benchmark import sample_discrete_decisions

    initial = sample_discrete_decisions(problem, pop_size, np.random.default_rng(opt_seed))
    return _optimize_surrogate_nsga2(
        predictor.lower_confidence_bound, problem, initial, n_gen, opt_seed,
    )


def optimize_mobo(predictor, task, opt_seed: int):
    """One run of upstream ``MOBOContinuous`` for one optimization seed."""

    from experiments.DL_MOBO_baseline import official_mobo
    from src.offline_moo_adapter import repair_offline_moo_decisions

    candidates = official_mobo.optimize_mobo(predictor, opt_seed)
    candidates = repair_offline_moo_decisions(task.problem, candidates)
    # The acquisition function is optimized by L-BFGS-B, so the NSGA-II
    # surrogate evaluation count is not defined for this method.
    return np.asarray(candidates, dtype=float), float("nan")


def evaluate_candidates(
    problem_name: str,
    task,
    predictor,
    data: dict[str, np.ndarray],
    candidates: np.ndarray,
):
    from src.metrics import candidate_metric_context, evaluate_final_candidates

    metrics = candidate_metric_context(
        problem_name, task.problem, data["metric_reference_values"],
    )
    evaluation = evaluate_final_candidates(
        task.problem, candidates, metrics, surrogate_y=predictor.predict(candidates),
    )
    if not len(evaluation["candidates"]):
        raise RuntimeError("No finite feasible candidates remained after true evaluation.")
    return evaluation


def test_mse(predictor, data: dict[str, np.ndarray]) -> float:
    from src.metrics import mse_or_nan

    prediction = predictor.predict(data["X_test"])
    return mse_or_nan(data["y_test"], prediction)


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
    com_config: dict[str, Any],
    mobo_config: dict[str, Any],
    search_config: dict[str, Any] | None = None,
) -> str:
    """Return the run identity hash for one DL/MOBO method."""

    vallina = method in VALLINA_NAMES
    relevant_config = {
        "method": method,
        "neural": neural_config if vallina else None,
        "com": com_config if method == "MultipleModels-COM" else None,
        "mobo": mobo_config if method == "MOBO-Vallina" else None,
        "search": (
            None if method == "MOBO-Vallina"
            else {**DEFAULT_SEARCH_CONFIG, **(search_config or {})}
        ),
    }
    return hashlib.sha256(
        json.dumps(relevant_config, sort_keys=True).encode("utf-8")
    ).hexdigest()


def read_success_keys(path: Path) -> set[tuple[Any, ...]]:
    from experiments.result_recording import candidate_archive_exists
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
                and not candidate_archive_exists(path.parent, row)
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
    com_config: dict[str, Any],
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
        method, neural_config, com_config, mobo_config, search_config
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
    device = resolve_device(device_name)
    training_started = time.perf_counter()
    try:
        if method == "MOBO-Vallina" and discrete:
            from experiments.DL_MOBO_baseline.discrete_mobo import fit_discrete_mobo_predictor

            predictor = fit_discrete_mobo_predictor(problem, data, mobo_config, offline_seed, device)
        elif method == "MOBO-Vallina":
            predictor = fit_mobo_predictor(
                data, mobo_config, offline_seed, device, task, pop_size
            )
        else:
            encode_x = None
            if discrete and task.is_discrete:
                from src.discrete_benchmark import integer_decisions

                def encode_x(x):
                    logits = task.to_logits(integer_decisions(x))
                    return logits.reshape(len(x), -1)

            from src.discrete_benchmark import PERMUTATION_ASSETS

            predictor = fit_neural_predictor(
                method,
                data,
                neural_config,
                com_config,
                offline_seed,
                device,
                encode_x=encode_x,
                # normalize_xs is False in the upstream permutation task files.
                normalize_x=problem not in PERMUTATION_ASSETS,
            )
            space = official_search_space(
                problem, task, encode_x,
                keep_upstream_to_integers=bool(
                    search_config["keep_upstream_to_integers"]
                ),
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
        optimization_started = time.perf_counter()
        try:
            if method == "MOBO-Vallina" and discrete:
                generation_count = discrete_mobo_generations(problem, mobo_config)
                candidates, evaluation_count = _optimize_discrete_mobo(
                    predictor, task.problem, pop_size, generation_count, opt_seed,
                )
            elif method == "MOBO-Vallina":
                candidates, evaluation_count = optimize_mobo(
                    predictor, task, opt_seed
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
                )
                generation_count = n_gen
            evaluation = evaluate_candidates(
                problem, task, predictor, data, candidates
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
        if on_result is not None:
            on_result(row)
        rows.append(row)
    return rows
