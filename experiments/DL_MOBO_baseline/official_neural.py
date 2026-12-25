"""Train the neural Vallina and COM baselines with Off-MOO-Bench classes.

The models, the data loaders and the trainers are the upstream objects in
``external/offline-moo``.  This module issues the calls of
the upstream end2end, multi_head and multiple_models experiments on the
N-row offline dataset of this repository and returns the trained models.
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
from typing import Any, Callable

import numpy as np

from experiments.DL_MOBO_baseline import VALLINA_NAMES
from experiments.DL_MOBO_baseline.core import (
    COM_ALGORITHM_KEYS,
    VALLINA_ALGORITHM_KEYS,
    Predictor,
    Standardizer,
    _matrix,
    ensure_import_paths,
    set_seed,
)

# The trainer modules import these at module level; only their other trainers
# and their experiment tracking use them.
_UNUSED_TRAINER_IMPORTS = ("higher", "wandb")

# Keys of the upstream ``configs/algorithm/<method>.yaml`` file and the
# ``train_mode`` that upstream derives from the method name.
METHOD_SETTINGS = {
    **dict.fromkeys(VALLINA_NAMES, (VALLINA_ALGORITHM_KEYS, "Vallina")),
    "MultipleModels-COM": (COM_ALGORITHM_KEYS, "com"),
}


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
) -> Predictor:
    """Train one of the four DNN baselines with the upstream trainer.

    ``normalize_x`` is the ``normalize_xs`` entry of the upstream task
    configuration: false for the permutation tasks, whose tours and item
    orders enter the model as they are.
    """

    import torch

    algorithm_keys, train_mode = METHOD_SETTINGS[method]
    upstream = upstream_modules()
    tkwargs = upstream.data.tkwargs
    # Upstream places every tensor with this module-level setting.
    tkwargs["device"] = torch.device(device)

    set_seed(model_seed)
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

    joint = method in ("End2End-Vallina", "MultiHead-Vallina")
    forward_objs = None
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        if joint:
            if method == "MultiHead-Vallina":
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
            for which_obj in range(n_obj):
                y0 = y[:, which_obj].copy().reshape(-1, 1)
                config["which_obj"] = which_obj
                config["input_shape"] = X[0].shape
                trainer = trainer_class(
                    model=list(model.obj2model.values())[which_obj], config=config
                )
                train_loader, val_loader, test_loader = loaders(y0)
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
