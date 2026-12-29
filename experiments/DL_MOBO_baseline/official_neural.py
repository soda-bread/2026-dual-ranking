"""Train the neural Off-MOO-Bench baselines with the upstream classes.

The models, the data loaders and the trainers are the upstream objects in
``external/offline-moo``.  This module issues the calls of
the upstream end2end, multi_head and multiple_models experiments on the
N-row offline dataset of this repository and returns the trained models.
The methods are the three Vallina models, the End2End and MultiHead models
trained with GradNorm and PcGrad, and the MultipleModels trainers COM, IOM,
RoMA, ICT and Tri-Mentoring.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import os
import sys
import tempfile
import types
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments.DL_MOBO_baseline import VALLINA_NAMES
from experiments.DL_MOBO_baseline.core import (
    BEST_ROWS_KEY,
    OFFLINE_MOO_ROOT,
    TRAINER_METHODS,
    VALLINA_ALGORITHM_KEYS,
    Predictor,
    Standardizer,
    _matrix,
    ensure_import_paths,
    set_seed,
)

# The trainer modules import these at module level.  wandb only tracks the
# experiment.  In those modules ``higher`` serves the ICT trainer alone;
# Tri-Mentoring uses the installed package through its own utilities.  Both
# methods are refused below when the package is missing.
_UNUSED_TRAINER_IMPORTS = ("higher", "wandb")

# Keys of the upstream ``configs/algorithm/<method>.yaml`` file and the
# ``train_mode`` that upstream derives from the method name.
METHOD_SETTINGS = {
    **dict.fromkeys(VALLINA_NAMES, (VALLINA_ALGORITHM_KEYS, "Vallina")),
    **{
        method: (keys, method.split("-", 1)[1])
        for method, (_, keys) in TRAINER_METHODS.items()
    },
}
TRI_MENTORING = "MultipleModels-TriMentoring"
ICT = "MultipleModels-ICT"
# Three proxies per objective, which upstream seeds through its own ``utils``
# module; both trainers need the ``higher`` package.
PROXY_ENSEMBLE_METHODS = (TRI_MENTORING, ICT)
# Project switches of the IOM block, see ``run_updates_in_upstream_order``,
# ``apply_updates_after_backward`` and ``track_particle_gradient``.
IOM_UPDATE_ORDER_KEY = "keep_upstream_update_order"
IOM_ACCUMULATION_KEY = "keep_upstream_gradient_accumulation"
IOM_FIXED_PARTICLES_KEY = "keep_upstream_fixed_particles"


def upstream_modules():
    """Import the upstream data, network and trainer modules."""

    ensure_import_paths()
    placeholders = [
        name
        for name in _UNUSED_TRAINER_IMPORTS
        if name not in sys.modules and importlib.util.find_spec(name) is None
    ]
    for name in placeholders:
        sys.modules[name] = types.ModuleType(name)
    try:
        return types.SimpleNamespace(
            data=importlib.import_module("off_moo_baselines.data"),
            multi_head_nets=importlib.import_module("off_moo_baselines.multi_head.nets"),
            multi_head_trainer=importlib.import_module("off_moo_baselines.multi_head.trainer"),
            multiple_nets=importlib.import_module(
                "off_moo_baselines.multiple_models.nets"
            ),
            multiple_trainer=importlib.import_module(
                "off_moo_baselines.multiple_models.trainer"
            ),
            end2end_nets=importlib.import_module("off_moo_baselines.end2end.nets"),
            end2end_trainer=importlib.import_module(
                "off_moo_baselines.end2end.trainer"
            ),
        )
    finally:
        for name in placeholders:
            sys.modules.pop(name, None)


def upstream_utils():
    """Upstream's top-level ``utils`` module, which keeps the seed of the run.

    The Tri-Mentoring model and trainer import it by that name.
    """

    ensure_import_paths()
    module = importlib.import_module("utils")
    if Path(module.__file__).resolve().parent != OFFLINE_MOO_ROOT.resolve():
        raise RuntimeError(
            f"`import utils` resolves to {module.__file__}; Tri-Mentoring needs "
            "utils.py of external/offline-moo under that name."
        )
    return module


def upstream_task_config(problem_name: str) -> dict[str, Any]:
    """Entries of the upstream ``configs/task`` file of a problem.

    As ``process_args`` in upstream ``utils.py``: the file named after the
    task, and ``default.yaml`` for a task without one.
    """

    import yaml

    from src.official_pool import official_task_name

    ensure_import_paths()
    task_id = official_task_name(problem_name)
    names = importlib.import_module("off_moo_bench.task_set").ALLTASKSDICT
    folder = OFFLINE_MOO_ROOT / "configs" / "task"
    paths = [folder / f"{name}.yaml" for name, value in names.items() if value == task_id]
    if not paths:
        raise ValueError(f"{task_id} is not an upstream task name.")
    path = next((path for path in paths if path.exists()), folder / "default.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@contextlib.contextmanager
def vector_rank_correlation(trainer_module):
    """Let the IOM trainer compute the rank correlation that it logs.

    Its ``train_step`` passes two vectors to ``spearman_correlation``, which
    reads the number of columns of a matrix and stops on a vector (upstream
    main ``64773b5`` included).  The value only enters the training
    statistics; the vectors are passed on as one-column matrices.
    """

    original = trainer_module.spearman_correlation

    def spearman_correlation(x, y):
        if x.dim() == 1:
            x, y = x.reshape(-1, 1), y.reshape(-1, 1)
        return original(x, y)

    trainer_module.spearman_correlation = spearman_correlation
    try:
        yield
    finally:
        trainer_module.spearman_correlation = original


def run_updates_in_upstream_order(trainer) -> None:
    """Let the upstream IOM ``train_step`` run as it is written.

    The step (main ``64773b5`` included) updates the forward model and then
    backpropagates the next loss through the graph of the same forward pass.
    Since torch 1.5 an optimizer marks the weights that it changes, and a
    backward pass stops when its graph holds a marked weight.  Here the three
    optimizers leave no mark, so the upstream statements run unchanged and in
    their order, as they did before torch 1.5, when an optimizer wrote its
    update through ``.data``:

    - the forward model is updated with the gradient of
      ``mse - mmd_param * d_loss``;
    - the second backward pass adds to the gradients of the first and runs
      through the updated weights of the forward model; the representation
      model is updated with that sum;
    - the third adds the gradient of ``d_loss``, so the discriminator is
      updated with ``(1 - 2 * mmd_param)`` times the gradient of its loss.
    """

    import torch

    def leave_no_mark(optimizer):
        step = optimizer.step
        own = [parameter for group in optimizer.param_groups for parameter in group["params"]]

        def run(*args, **kwargs):
            with contextlib.ExitStack() as stack:
                for parameter in own:
                    stack.enter_context(
                        torch.autograd._unsafe_preserve_version_counter(parameter)
                    )
                return step(*args, **kwargs)

        optimizer.step = run

    for optimizer in (trainer.forward_opt, trainer.rep_opt, trainer.discriminator_opt):
        leave_no_mark(optimizer)


def install_iom_updates(trainer, method_config) -> None:
    """Select how the IOM training step applies its three updates."""

    in_order = bool(method_config.get(IOM_UPDATE_ORDER_KEY, True))
    accumulate = bool(method_config.get(IOM_ACCUMULATION_KEY, True))
    if in_order and not accumulate:
        raise ValueError(
            f"{IOM_UPDATE_ORDER_KEY}: true runs the upstream statements, in which the "
            f"gradients add up; set {IOM_ACCUMULATION_KEY}: true with it."
        )
    if in_order:
        run_updates_in_upstream_order(trainer)
    else:
        apply_updates_after_backward(trainer, accumulate=accumulate)


def apply_updates_after_backward(trainer, accumulate: bool = False) -> None:
    """Apply the three updates of an IOM training step when the step returns.

    This is the variant of ``run_updates_in_upstream_order`` that keeps
    torch's check: the upstream statements run unchanged, every backward pass
    sees the weights of the forward pass, and the updates follow afterwards.

    Each optimizer applies the gradient of the loss whose ``backward`` call
    precedes its ``step``: ``mse - mmd_param * d_loss`` for the forward and
    the representation model, ``d_loss`` for the discriminator, as the IOM
    paper trains them.  With ``accumulate`` the gradients add up over the
    ``backward`` calls instead, as ``.grad`` does in the upstream statements;
    the discriminator then receives ``(1 - 2 * mmd_param)`` times the
    gradient of its loss.
    """

    optimizers = (trainer.forward_opt, trainer.rep_opt, trainer.discriminator_opt)
    parameters = [
        parameter
        for optimizer in optimizers
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    pending = []

    def defer(optimizer):
        step = optimizer.step
        own = [parameter for group in optimizer.param_groups for parameter in group["params"]]

        def record():
            gradients = [None if p.grad is None else p.grad.clone() for p in own]
            pending.append((step, own, gradients))
            if not accumulate:
                for parameter in parameters:
                    parameter.grad = None

        optimizer.step = record

    for optimizer in optimizers:
        defer(optimizer)
    train_step = trainer.train_step

    def run(x, y, statistics):
        pending.clear()
        statistics = train_step(x, y, statistics)
        for step, own, gradients in pending:
            for parameter, gradient in zip(own, gradients):
                parameter.grad = gradient
            step()
        return statistics

    trainer.train_step = run


class _GradientTrackingTorch:
    """``torch`` for the upstream particle step, with a ``no_grad`` that tracks."""

    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    @staticmethod
    def no_grad():
        return contextlib.nullcontext()


def track_particle_gradient(trainer, trainer_module) -> None:
    """Let the IOM particles follow the gradient of the predicted score.

    Upstream's ``optimize`` (main ``64773b5`` included) computes the
    representation of the particles inside ``torch.no_grad()``, so the
    predicted score has no path back to them.  Their gradient is then
    ``entropy_coefficient`` times the entropy gradient, which is zero with
    the upstream value 0: the particles never leave the best offline rows.
    The comment on that line asks for inference mode, and the upstream COM
    trainer differentiates the score in the same step.

    Here the upstream statements run unchanged, and ``torch.no_grad()`` does
    nothing while ``optimize`` runs.  Its other use there wraps the update of
    ``.data``, which records no gradient either way.
    """

    optimize = trainer.optimize

    def run(x, steps, **kwargs):
        torch = trainer_module.torch
        trainer_module.torch = _GradientTrackingTorch(torch)
        try:
            return optimize(x, steps, **kwargs)
        finally:
            trainer_module.torch = torch

    trainer.optimize = run


class _RunDeviceIndex:
    """Sorted indices whose ``cuda()`` is the tensor on the device of the run."""

    def __init__(self, index, device):
        self._index, self._device = index, device

    def cuda(self):
        import torch

        return torch.as_tensor(self._index).to(self._device)


class _RunDeviceNumpy:
    """``numpy`` for the upstream co-teaching loss, see ``sort_on_run_device``."""

    def __init__(self, numpy, device):
        self._numpy, self._device = numpy, device

    def __getattr__(self, name):
        return getattr(self._numpy, name)

    def argsort(self, *args, **kwargs):
        return _RunDeviceIndex(self._numpy.argsort(*args, **kwargs), self._device)


def sort_on_run_device(trainer, trainer_module, device) -> None:
    """Let the ICT trainer run on a device other than the default CUDA device.

    Upstream's ``loss_coteaching`` (main ``64773b5`` included) sorts the
    losses with ``np.argsort(...).cuda()``, which stops on a machine without
    CUDA.  Here the upstream statements run unchanged, and that ``cuda()``
    call moves the sorted indices to the device of the run instead.  On the
    default CUDA device the two are the same.
    """

    loss_coteaching = trainer.loss_coteaching

    def run(*args, **kwargs):
        numpy = trainer_module.np
        trainer_module.np = _RunDeviceNumpy(numpy, device)
        try:
            return loss_coteaching(*args, **kwargs)
        finally:
            trainer_module.np = numpy

    trainer.loss_coteaching = run


def upstream_z_score(values: np.ndarray) -> Standardizer:
    """Statistics of ``DatasetBuilder.update_x_statistics`` on the given rows."""

    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    deviation = np.sqrt(np.square(values - mean).mean(axis=0))
    return Standardizer(mean=mean, scale=np.where(deviation == 0.0, 1.0, deviation))


def pruned_rows(y: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Rows upstream keeps: the best ``data_preserved_ratio`` by NSGA-II order."""

    if not config["data_pruning"]:
        return np.arange(len(y))
    from src.off_moo_selection import get_N_nondominated_index

    count = int(len(y) * float(config["data_preserved_ratio"]))
    if count < 2:
        raise ValueError(
            f"Data pruning keeps {count} of {len(y)} rows; the trainer needs a "
            "training and a validation row."
        )
    return np.asarray(get_N_nondominated_index(np.asarray(y), count), dtype=int)


def fit_official_predictor(
    method: str,
    data: dict[str, np.ndarray],
    method_config: dict[str, Any],
    model_seed: int,
    device,
    *,
    encode_x: Callable[[np.ndarray], np.ndarray] | None = None,
    normalize_x: bool = True,
    task_config: dict[str, Any] | None = None,
) -> Predictor:
    """Train one of the DNN baselines with the upstream trainer.

    ``normalize_x`` is the ``normalize_xs`` entry of the upstream task
    configuration: false for the permutation tasks, whose tours and item
    orders enter the model as they are.  ``task_config`` holds the entries of
    that configuration (``upstream_task_config``); RoMA reads ``is_discrete``.
    """

    import torch

    algorithm_keys, train_mode = METHOD_SETTINGS[method]
    if method in PROXY_ENSEMBLE_METHODS and importlib.util.find_spec("higher") is None:
        raise RuntimeError(
            f"{method} needs the `higher` package of requirements.txt."
        )
    upstream = upstream_modules()
    tkwargs = upstream.data.tkwargs
    # Upstream places every tensor with this module-level setting.
    tkwargs["device"] = torch.device(device)

    set_seed(model_seed)
    if method in PROXY_ENSEMBLE_METHODS:
        # The model and the trainer seed each proxy on their own and return to
        # the seed of the run, which upstream's set_seed records.
        upstream_utils().set_seed(int(model_seed))
    x_train = _matrix(data["X_train"], "X_train")
    y_train = _matrix(data["y_train"], "y_train")
    features = x_train if encode_x is None else encode_x(x_train)
    # As upstream: statistics of the whole offline dataset, then pruning.
    if normalize_x:
        x_scaler = upstream_z_score(features)
    else:
        width = features.shape[1]
        x_scaler = Standardizer(mean=np.zeros(width), scale=np.ones(width))
    y_scaler = upstream_z_score(y_train)
    kept = pruned_rows(y_train, method_config)
    X = x_scaler.transform(features[kept])
    y = y_scaler.transform(y_train[kept])

    config = {key: method_config[key] for key in algorithm_keys}
    if config["data_pruning"]:
        config["data_preserved_ratio"] = float(config["data_preserved_ratio"])
    config.update(use_wandb=False, save_ckpt_metric="rank_corr")
    if "is_discrete" in (task_config or {}):
        config["is_discrete"] = task_config["is_discrete"]
    n_dim, n_obj = X.shape[1], y.shape[1]
    hidden_size = [int(width) for width in method_config["hidden_size"]]
    val_ratio = float(method_config["val_ratio"])
    batch_size = int(config["batch_size"])
    if not 0 < int(val_ratio * len(X)) < len(X):
        raise ValueError(
            f"{len(X)} rows cannot be split into a training and a validation part."
        )

    def loaders(targets):
        # Upstream also passes its test set, which the trainer only logs.
        # Every pass over a loader draws from the random stream, so a test
        # loader must exist for the stream to match; one row is enough.
        return upstream.data.get_dataloader(
            X, targets, X[:1], targets[:1], val_ratio=val_ratio, batch_size=batch_size
        )

    def launch(trainer, train_loader, val_loader, test_loader):
        # The trainer runs unchanged.  Its per-epoch evaluation passes over the
        # loaders, which advances the random stream, so it cannot be skipped
        # without changing the trained weights.  It prints a few lines per
        # epoch and writes a checkpoint, which the upstream run never loads,
        # when the validation rank correlation improves.
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            # obtain_x_neg copies a tensor with torch.tensor on every batch.
            warnings.filterwarnings("ignore", message="To copy construct from a tensor")
            # One validation row has no rank spread.
            warnings.filterwarnings("ignore", message=r"std\(\): degrees of freedom")
            trainer.launch(train_loader, val_loader, test_loader, retrain_model=True)

    # One model for all objectives: End2End and MultiHead with every trainer.
    multi_head = method.startswith("MultiHead-")
    joint = multi_head or method.startswith("End2End-")
    forward_objs = None
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        if joint:
            if multi_head:
                model = upstream.multi_head_nets.MultiHeadModel(
                    n_dim=n_dim,
                    n_obj=n_obj,
                    hidden_size=hidden_size[0],
                    save_path=os.path.join(checkpoint_dir, "MultiHead.pt"),
                )
                # Upstream stores the heads in a plain dict. Module.to() and
                # Module.eval() alone only reach the shared feature extractor.
                model.set_kwargs(**tkwargs)
                forward_objs = tuple(model.obj2head)
                trainer_class = upstream.multi_head_trainer.get_trainer(train_mode)
            else:
                model = upstream.end2end_nets.End2EndModel(
                    n_dim=n_dim,
                    n_obj=n_obj,
                    hidden_size=hidden_size,
                    save_path=os.path.join(checkpoint_dir, "End2End.pt"),
                ).to(**tkwargs)
                trainer_class = upstream.end2end_trainer.get_trainer(train_mode)
            trainer = trainer_class(forward_model=model, config=config)
            train_loader, val_loader, test_loader = loaders(y)
            launch(trainer, train_loader, val_loader, test_loader)
            if forward_objs is not None:
                for head in model.obj2head.values():
                    head.eval()
            models = (model,)
        else:
            model = upstream.multiple_nets.MultipleModels(
                n_dim=n_dim,
                n_obj=n_obj,
                train_mode=train_mode,
                hidden_size=hidden_size,
                save_dir=checkpoint_dir,
                save_prefix=f"MultipleModels-{train_mode}",
            )
            model.set_kwargs(**tkwargs)
            trainer_class = upstream.multiple_trainer.get_trainer(train_mode)
            bridge = (
                vector_rank_correlation if train_mode == "IOM" else contextlib.nullcontext
            )
            for which_obj in range(n_obj):
                y0 = y[:, which_obj].copy().reshape(-1, 1)
                config["which_obj"] = which_obj
                config["input_shape"] = X[0].shape
                if BEST_ROWS_KEY in method_config:
                    # As upstream: the best rows of this objective among all
                    # rows that are split into training and validation.
                    index = np.argsort(y0.squeeze())[: int(method_config[BEST_ROWS_KEY])]
                    config["best_x"] = torch.from_numpy(deepcopy(X[index])).to(**tkwargs)
                    config["best_y"] = torch.from_numpy(deepcopy(y0[index])).to(**tkwargs)
                    config["x"] = torch.from_numpy(deepcopy(X)).to(**tkwargs)
                    config["y"] = torch.from_numpy(deepcopy(y0)).to(**tkwargs)
                trainer = trainer_class(
                    model=list(model.obj2model.values())[which_obj], config=config
                )
                if train_mode == "IOM":
                    install_iom_updates(trainer, method_config)
                    if not method_config.get(IOM_FIXED_PARTICLES_KEY, True):
                        track_particle_gradient(trainer, upstream.multiple_trainer)
                elif method == ICT:
                    sort_on_run_device(
                        trainer, upstream.multiple_trainer, tkwargs["device"]
                    )
                train_loader, val_loader, test_loader = loaders(y0)
                with bridge(upstream.multiple_trainer):
                    launch(trainer, train_loader, val_loader, test_loader)
            models = tuple(model.obj2model.values())
        training_rows = len(train_loader.dataset)

    for trained in models:
        trained.eval()
    return Predictor(
        models=models,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        device=device,
        joint=joint,
        forward_objs=forward_objs,
        encode_x=encode_x,
        search_rows=kept,
        fit_size=training_rows,
    )
