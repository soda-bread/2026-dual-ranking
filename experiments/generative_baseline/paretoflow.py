"""ParetoFlow run with the Off-MOO-Bench implementation.

The proxies, the flow model, their training functions and the sampler are the
upstream objects in ``external/offline-moo/off_moo_baselines/paretoflow``.
This module issues the calls of upstream ``paretoflow_experiments.py``
(``train_proxies``, ``train_flow_matching``, ``sampling``) on the N-row offline
dataset of this repository.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import math
import os
import tempfile
import types

import numpy as np

from experiments.generative_baseline.common import (
    decode_candidates,
    matrix,
    proxy_tensor,
    set_seed,
)

# Keys of upstream ``paretoflow_args.py`` that this runner reads.
PROXY_ARGUMENT_KEYS = (
    "proxies_epochs",
    "proxies_lr",
    "proxies_lr_decay",
    "proxies_batch_size",
    "proxies_val_ratio",
)
FLOW_ARGUMENT_KEYS = (
    "fm_validation_size",
    "fm_batch_size",
    "fm_prob_path",
    "fm_hidden_size",
    "fm_sigma",
    "fm_gamma",
    "fm_sampling_steps",
    "fm_epochs",
    "fm_lr",
    "fm_patience",
    "fm_O",
    "fm_K",
    "fm_gt",
    "fm_threshold",
    "fm_distance_metrics",
    "fm_init_method",
    "fm_adaptive",
)


def upstream_modules(device):
    """Import upstream's ParetoFlow modules and point them at ``device``."""

    import torch

    from src.offline_moo_adapter import ensure_offline_moo_on_path

    ensure_offline_moo_on_path()
    import off_moo_baselines.paretoflow.paretoflow_nets as nets
    import off_moo_baselines.paretoflow.paretoflow_utils as utils

    # Upstream places its tensors with these module-level settings.
    nets.device = utils.device = torch.device(device)
    utils.tkwargs["device"] = torch.device(device)
    return types.SimpleNamespace(nets=nets, utils=utils)


@contextlib.contextmanager
def _quiet():
    """Drop the progress bars and per-epoch lines that upstream prints."""

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
        io.StringIO()
    ):
        yield


def check_config(config, proxy_config):
    missing = [key for key in FLOW_ARGUMENT_KEYS if key not in config]
    missing += [
        key
        for key in (
            "validation_fraction",
            "keep_upstream_selection",
            "clip_every_continuous_task",
            "keep_upstream_final_designs",
        )
        if key not in config
    ]
    missing += [key for key in (*PROXY_ARGUMENT_KEYS, "hidden_size") if key not in proxy_config]
    if missing:
        raise ValueError(f"ParetoFlow configuration is missing keys: {missing}.")
    if not 0.0 < float(config["validation_fraction"]) < 1.0:
        raise ValueError("paretoflow.validation_fraction must be in (0, 1).")
    if not 0.0 < float(proxy_config["proxies_val_ratio"]) < 1.0:
        raise ValueError("proxy.proxies_val_ratio must be in (0, 1).")


def validation_row_count(row_count, fraction):
    """Rows that validate the flow model.

    Upstream holds out the last ``fm_validation_size = 1000`` rows of its
    dataset.  The offline datasets here hold 50 to 1,000 rows, so the count is
    a fraction of ``N``.
    """

    count = max(1, int(float(fraction) * int(row_count)))
    if count >= int(row_count):
        raise ValueError(f"{row_count} rows leave no training row for the flow model.")
    return count


def upstream_steps_per_epoch(official_rows, config):
    """Optimizer steps of one upstream epoch on a problem.

    Upstream trains the flow model on its dataset without the last
    ``fm_validation_size`` rows, in batches of ``fm_batch_size``.  A
    60,000-row dataset gives 461 steps per epoch.
    """

    rows = int(official_rows) - int(config["fm_validation_size"])
    if rows <= 0:
        raise ValueError(
            f"An official dataset of {official_rows} rows leaves no training row "
            f"after fm_validation_size = {config['fm_validation_size']}."
        )
    return math.ceil(rows / int(config["fm_batch_size"]))


class FixedStepLoader:
    """A data loader that gives upstream ``training`` a fixed number of batches.

    Upstream ``training`` validates after every pass over its loader.  One pass
    over this loader is ``steps`` batches of the wrapped loader, which starts
    its next shuffled pass over the rows whenever it runs out.
    """

    def __init__(self, loader, steps):
        self.steps = int(steps)
        if self.steps < 1:
            raise ValueError("A training epoch needs at least one optimizer step.")
        self._batches = self._passes(loader)

    @staticmethod
    def _passes(loader):
        while True:
            yield from loader

    def __len__(self):
        return self.steps

    def __iter__(self):
        return itertools.islice(self._batches, self.steps)


def proxy_training_rows(row_count, proxy_config):
    """Rows that train a proxy.

    Upstream ``get_dataloader`` splits ``int(val_ratio * rows)`` rows off at
    random for training and validates on the rest; ``train_proxies`` passes
    ``val_ratio = 1 - proxies_val_ratio``.
    """

    return int((1 - float(proxy_config["proxies_val_ratio"])) * int(row_count))


class ParetoFlowModel:
    def __init__(self, flow, proxy, device, validation_nll, steps_per_epoch, fit_size=None):
        self.flow = flow
        self.proxy = proxy
        self.device = device
        # Rows that trained the proxies; the result row records them.
        self.fit_size = None if fit_size is None else int(fit_size)
        self.validation_loss_history = tuple(float(v) for v in validation_nll)
        self.epochs_trained = len(self.validation_loss_history)
        self.steps_per_epoch = int(steps_per_epoch)
        self.training_steps = self.epochs_trained * self.steps_per_epoch
        self.best_validation_loss = (
            min(self.validation_loss_history)
            if self.validation_loss_history
            else float("nan")
        )


def train_proxies(upstream, X, y, proxy_config, model_seed, device, store):
    """Upstream ``train_proxies`` and the proxy loading of ``sampling``."""

    utils = upstream.utils
    set_seed(model_seed)
    n_dim, n_obj = X.shape[1], y.shape[1]
    hidden_size = [int(width) for width in proxy_config["hidden_size"]]
    prefix = "MultipleModels-Vallina"
    args = types.SimpleNamespace(
        proxies_lr=float(proxy_config["proxies_lr"]),
        proxies_lr_decay=float(proxy_config["proxies_lr_decay"]),
        proxies_epochs=int(proxy_config["proxies_epochs"]),
    )
    model = utils.MultipleModels(
        n_dim=n_dim,
        n_obj=n_obj,
        train_mode="Vallina",
        hidden_size=hidden_size,
        save_dir=store,
        save_prefix=prefix,
    )
    model.set_kwargs(**utils.tkwargs)
    for which_obj in range(n_obj):
        y0 = y[:, which_obj].copy().reshape(-1, 1)
        trainer = utils.SingleModelBaseTrainer(
            model=list(model.obj2model.values())[which_obj],
            which_obj=which_obj,
            args=args,
        )
        train_loader, val_loader = utils.get_dataloader(
            X,
            y0,
            val_ratio=1 - float(proxy_config["proxies_val_ratio"]),
            batch_size=int(proxy_config["proxies_batch_size"]),
        )
        trainer.launch(train_loader, val_loader)

    # ``sampling`` builds new models and loads the checkpoint with the highest
    # validation PCC of every objective.
    classifiers = []
    for which_obj in range(n_obj):
        classifier = utils.SingleModel(
            input_size=n_dim,
            which_obj=which_obj,
            hidden_size=hidden_size,
            save_dir=store,
            save_prefix=prefix,
        )
        if not os.path.exists(classifier.save_path):
            raise RuntimeError(
                f"The upstream proxy trainer saved no checkpoint for objective "
                f"{which_obj}: its validation PCC never exceeded -1."
            )
        classifier.load()
        classifier = classifier.to(device)
        classifier.eval()
        for parameter in classifier.parameters():
            parameter.requires_grad_(False)
        classifiers.append(classifier)
    return classifiers


def train_flow_matching(upstream, X, config, model_seed, device, store, steps_per_epoch):
    """Upstream ``train_flow_matching`` and the model loading of ``sampling``.

    An epoch of upstream ``training`` is ``steps_per_epoch`` optimizer steps,
    the number that one pass over the upstream dataset takes.  One pass over
    50 to 1,000 offline rows would be 1 to 8 steps.
    """

    import torch
    from torch.utils.data import DataLoader

    nets, utils = upstream.nets, upstream.utils
    set_seed(model_seed)
    validation_rows = validation_row_count(len(X), config["validation_fraction"])
    data_size = len(X) - validation_rows
    X_test = X[data_size:]
    X = X[:data_size]
    n_dim = X.shape[1]

    training_loader = FixedStepLoader(
        DataLoader(
            utils.DesignDataset(X), batch_size=int(config["fm_batch_size"]), shuffle=True
        ),
        steps_per_epoch,
    )
    val_loader = DataLoader(
        utils.DesignDataset(X_test), batch_size=int(config["fm_batch_size"]), shuffle=False
    )
    net = nets.VectorFieldNet(n_dim, int(config["fm_hidden_size"]))
    net = net.to(device)
    model = nets.FlowMatching(
        net,
        float(config["fm_sigma"]),
        n_dim,
        int(config["fm_sampling_steps"]),
        prob_path=str(config["fm_prob_path"]),
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad == True],  # noqa: E712
        lr=float(config["fm_lr"]),
    )
    name = os.path.join(store, "flow_matching")
    nll_val = utils.training(
        name=name,
        max_patience=int(config["fm_patience"]),
        num_epochs=int(config["fm_epochs"]),
        model=model,
        optimizer=optimizer,
        training_loader=training_loader,
        val_loader=val_loader,
    )
    # The checkpoint with the lowest validation NLL, as ``sampling`` loads it.
    model_best = torch.load(name + ".model", weights_only=False)
    model_best = model_best.to(device)
    model_best.eval()
    return model_best, nll_val


def fit_paretoflow(data, config, proxy_config, model_seed, device, official_rows):
    """Train the proxies and the flow model on the offline rows of ``data``.

    ``official_rows`` is the row count of the dataset that upstream trains on
    for this problem; it sets the optimizer steps between two validations.
    """

    from experiments.DL_MOBO_baseline.core import Predictor
    from experiments.DL_MOBO_baseline.official_neural import upstream_z_score

    check_config(config, proxy_config)
    steps_per_epoch = upstream_steps_per_epoch(official_rows, config)
    upstream = upstream_modules(device)
    x = matrix(data["X_train"], "X_train")
    y = matrix(data["y_train"], "y_train")
    # ``ob.make(..., x_normalize_method="z-score", y_normalize_method="z-score")``.
    x_scaler = upstream_z_score(x)
    y_scaler = upstream_z_score(y)
    X = x_scaler.transform(x)
    Y = y_scaler.transform(y)
    with tempfile.TemporaryDirectory() as store, _quiet():
        classifiers = train_proxies(
            upstream, X, Y, proxy_config, model_seed, device, store
        )
        flow, nll_val = train_flow_matching(
            upstream, X, config, model_seed, device, store, steps_per_epoch
        )
    proxy = Predictor(
        models=tuple(classifiers),
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        device=device,
        joint=False,
    )
    # The proxies train on a random 90% of the rows and the flow model on
    # the rows before the last 10%; neither is fitted on all N rows.
    return ParetoFlowModel(
        flow, proxy, device, nll_val, steps_per_epoch,
        fit_size=proxy_training_rows(len(X), proxy_config),
    )


class _OfficialPoolTaskAdapter:
    """Expose only the selected official-pool subset to upstream's sampler."""

    def __init__(self, task, data, proxy, clip_every_continuous_task=True):
        from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS

        self.problem = task.problem
        # Upstream ``Task.is_continuous`` (commit 64773b5): the sampler clips
        # its samples to the bounds of such a task.
        self.is_continuous = bool(clip_every_continuous_task) and (
            getattr(self.problem, "name", None) not in DISCRETE_BENCHMARK_PROBLEMS
        )
        self.proxy = proxy
        self.x = matrix(data["X_train"], "X_train")
        self.y = matrix(data["y_train"], "y_train")
        self.xl = np.asarray(self.problem.xl, dtype=float)
        self.xu = np.asarray(self.problem.xu, dtype=float)
        self.nadir_point = np.max(self.y, axis=0)
        self.is_discrete = False
        self.is_sequence = False
        self._y_min = np.min(self.y, axis=0)
        self._y_span = np.maximum(np.max(self.y, axis=0) - self._y_min, 1e-12)

    def normalize_x(self, values):
        return self.proxy.x_scaler.transform(values)

    def denormalize_x(self, values):
        # paretoflow_sample sends this temporary set to ``predict`` for a
        # hypervolume that it only prints.  Keep it standardized; the returned
        # archive is converted to task coordinates in ``select_solutions``.
        # The sampler squeezes the set first; restore its ``(rows, D)`` shape.
        return np.asarray(values, dtype=float).reshape(-1, self.x.shape[1])

    def normalize_y(self, values, normalization_method="z-score"):
        if normalization_method == "min-max":
            return (np.asarray(values, dtype=float) - self._y_min) / self._y_span
        return self.proxy.y_scaler.transform(values)

    def predict(self, values):
        # The true objectives are queried only by the shared evaluator.
        import torch

        inputs = torch.as_tensor(
            values, dtype=torch.float32, device=self.proxy.device
        )
        with torch.no_grad():
            return proxy_tensor(
                self.proxy, inputs, x_is_scaled=True, y_scaled=False
            ).cpu().numpy()

    def get_N_non_dominated_solutions(self, N, return_x=True, return_y=True):
        from src.off_moo_selection import get_N_nondominated_index

        requested = int(N)
        indices = np.asarray(
            get_N_nondominated_index(self.y, min(requested, len(self.y))), dtype=int
        )
        if len(indices) < requested:
            # The sampler needs one starting design per weight vector (300 or
            # more); a smaller offline dataset is repeated.
            indices = np.resize(indices, requested)
        selected_x, selected_y = self.x[indices], self.y[indices]
        return (
            selected_x if return_x else None,
            selected_y if return_y else None,
        )


class _DesignRows(list):
    """The sampler's archive, with every stored design of shape ``(D,)``.

    Upstream ``paretoflow_sample`` stores ``candidates[index].squeeze()``.
    With one decision variable that tensor has no dimension, the start designs
    have shape ``(1,)``, and ``torch.stack`` rejects the mixture.
    """

    def __init__(self, rows, n_dim):
        super().__init__(rows)
        self.n_dim = int(n_dim)

    def __setitem__(self, index, row):
        design, score = row
        super().__setitem__(index, (design.reshape(self.n_dim), score))


@contextlib.contextmanager
def keep_design_dimension(flow):
    """Let upstream ``paretoflow_sample`` run on one decision variable.

    The archive that ``initialize_pareto_set`` returns becomes a
    ``_DesignRows`` for the duration of the block.  The sampler also squeezes
    the two stacked archives, which ``_OfficialPoolTaskAdapter.denormalize_x``
    and ``generate_paretoflow`` reshape to ``(rows, D)``.  With two or more
    variables and two or more rows none of the three changes a value.
    """

    initialize = flow.initialize_pareto_set

    def initialize_rows(*args, **kwargs):
        return _DesignRows(initialize(*args, **kwargs), flow.D)

    flow.initialize_pareto_set = initialize_rows
    try:
        yield
    finally:
        del flow.initialize_pareto_set


class _AnyProblemType(type):
    def __instancecheck__(cls, instance):
        return True


class _AnyProblem(metaclass=_AnyProblemType):
    """Every problem is an instance of this class."""


@contextlib.contextmanager
def sampler_clips_continuous_task(nets, task):
    """Let the pinned sampler clip its samples on every continuous task.

    The pinned ``paretoflow_sample`` clips to the task bounds only if the
    problem is a ``DTLZ`` or a ``SyntheticProblem``.  Since upstream commit
    64773b5 (2026-12-02) it also does so if ``task.is_continuous``.  For such
    a task the name ``DTLZ`` of the upstream module stands for every problem
    during the block, so the pinned test passes.  The name is used nowhere
    else in that module.
    """

    if not task.is_continuous:
        yield
        return
    pinned = nets.DTLZ
    nets.DTLZ = _AnyProblem
    try:
        yield
    finally:
        nets.DTLZ = pinned


@contextlib.contextmanager
def selection_indices_of_upstream_main(nets):
    """Give upstream's selection the index function of upstream main.

    ``get_N_non_dominated_solutions`` calls ``get_N_nondominated_indices`` of
    ``off_moo_bench/utils.py``.  At the pinned revision that function returns
    positions inside the last front as rows of the archive; upstream commit
    03c0867 (2026-12-01) maps them back to rows.  The function of upstream
    main is in place while the selection runs, and the upstream files are not
    edited.
    """

    from src.off_moo_selection import get_N_nondominated_indices

    pinned = nets.get_N_nondominated_indices
    nets.get_N_nondominated_indices = get_N_nondominated_indices
    try:
        yield
    finally:
        nets.get_N_nondominated_indices = pinned


def select_solutions(upstream, archive, proxy, output_size, keep_upstream_selection):
    """Reduce the sampler's archive as the end of ``paretoflow_sample`` does.

    Upstream removes duplicates, denormalizes the designs and keeps
    ``num_solutions`` of them by non-dominated rank and crowding distance of
    the proxy predictions.  Its ``get_N_non_dominated_solutions`` gives the
    proxies the denormalized designs, although they were trained on
    normalized ones, and ranks the negated predictions as if they were
    minimized.  ``keep_upstream_selection`` calls that function as it is, with
    the index function of upstream main (``selection_indices_of_upstream_main``);
    otherwise the proxies predict from normalized designs and the predictions
    are ranked as minimized objectives with the same selection code.
    """

    import torch

    flow_class = upstream.nets.FlowMatching
    archive = np.asarray(archive)
    unique = flow_class.remove_duplicates([torch.as_tensor(row) for row in archive])
    standardized = torch.stack(unique, dim=0).reshape(-1, archive.shape[1])
    designs = proxy.x_scaler.inverse(standardized.cpu().detach().numpy())
    if keep_upstream_selection:
        placeholder = np.zeros((len(designs), len(proxy.models)))
        with selection_indices_of_upstream_main(upstream.nets):
            designs, _ = flow_class.get_N_non_dominated_solutions(
                designs, placeholder, int(output_size), list(proxy.models)
            )
        return designs
    from src.off_moo_selection import get_N_nondominated_index

    predicted = proxy.predict(designs)
    keep = get_N_nondominated_index(predicted, min(int(output_size), len(designs)))
    return designs[np.asarray(keep, dtype=int)]


def generate_paretoflow(model, data, config, opt_seed, output_size, task):
    upstream = upstream_modules(model.device)
    set_seed(opt_seed)
    adapter = _OfficialPoolTaskAdapter(
        task, data, model.proxy, bool(config["clip_every_continuous_task"])
    )
    neighborhood_size = int(config["fm_K"])
    if neighborhood_size == 0:
        neighborhood_size = data["y_train"].shape[1] + 1
    with _quiet(), keep_design_dimension(model.flow), sampler_clips_continuous_task(
        upstream.nets, adapter
    ):
        archive, _ = model.flow.paretoflow_sample(
            list(model.proxy.models),
            T=int(config["fm_sampling_steps"]),
            O=int(config["fm_O"]),
            K=neighborhood_size,
            num_solutions=int(output_size),
            distance=str(config["fm_distance_metrics"]),
            init_method=str(config["fm_init_method"]),
            g_t=float(config["fm_gt"]),
            task=adapter,
            task_name="official-pool",
            t_threshold=float(config["fm_threshold"]),
            adaptive=bool(config["fm_adaptive"]),
            gamma=float(config["fm_gamma"]),
        )
    # The sampler squeezes the archive that it returns.
    archive = np.asarray(archive).reshape(-1, adapter.x.shape[1])
    designs = select_solutions(
        upstream, archive, model.proxy, output_size,
        bool(config["keep_upstream_selection"]),
    )
    # Upstream evaluates the selected designs without the MO-Portfolio repair.
    designs = decode_candidates(
        task.problem, designs, portfolio=not bool(config["keep_upstream_final_designs"])
    )
    return designs, model.proxy.predict(designs)
