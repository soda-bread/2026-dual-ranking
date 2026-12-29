"""MOBO-Vallina on continuous tasks with the Off-MOO-Bench solver class.

``MOBOContinuous`` is copied from ``off_moo_baselines/mobo/mobo_vallina.py`` of
lamda-bbo/offline-moo, and ``test_core.py`` compares it with the submodule.
The upstream module itself cannot be imported here: it loads operator tables
written for pymoo 0.5.  The functions after the class issue the calls of
``off_moo_baselines/mobo/experiment.py::run`` on the N-row offline dataset of
this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import torch
from botorch import fit_gpytorch_mll
from botorch.acquisition.multi_objective import monte_carlo as _botorch_monte_carlo
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning,
)
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls import ExactMarginalLogLikelihood
from numpy import ndarray
from torch import Tensor

from experiments.DL_MOBO_baseline.core import BoundsScaler, _matrix, set_seed
from src.off_moo_selection import get_N_nondominated_index

# Upstream ``mobo_utils.tkwargs`` selects CUDA when it is available; the device
# is set by ``fit_mobo_predictor`` here.
tkwargs = {"dtype": torch.double, "device": torch.device("cpu")}


def qNoisyExpectedHypervolumeImprovement(*, partitioning=None, **kwargs):
    """Build qNEHVI without the argument that only old BoTorch accepts.

    BoTorch 0.8.5, which upstream pins, collects ``partitioning`` in
    ``**kwargs`` and never reads it.  BoTorch 0.10 has no such parameter.
    """

    return _botorch_monte_carlo.qNoisyExpectedHypervolumeImprovement(**kwargs)


# ---- copied from off_moo_baselines/mobo/mobo_vallina.py (do not edit) ----
class MOBOContinuous:
    def __init__(
        self,
        X_init: Tensor,
        Y_init: Tensor,
        config: dict,
        solver_kwargs: dict,
        train_gp_data_size: int = 256,
        output_size: int = 256,
        negate=True,
    ) -> None:
        """
        args:
            X_init: '(N,D)' data of decision variable.
            Y_init: '(N,m)' data of objective values.
            ref_point : '(m,)' reference point.
            train_gp_data_size: Size of data for fitting GP.
            bounds: '(2, D)' bounds of decision variable.
            output_size: Size of data for evluating once.
        """
        self.config = config
        self.dim = X_init.shape[1]
        self.num_obj = Y_init.shape[1]

        assert (
            self.num_obj < 5
        ), "Due to high computational cost, MOBO-qNEHVI is suggested to run on a continuous problem with less than 5 objectives."

        self.X_init, self.Y_init = self._sample_data(
            X_init.detach().cpu().numpy(),
            Y_init.detach().cpu().numpy(),
            train_gp_data_size,
        )
        bounds_ = np.ones((2, self.dim))
        bounds_[0] = solver_kwargs["xl"]
        bounds_[1] = solver_kwargs["xu"]
        self.bounds = torch.from_numpy(bounds_).to(**tkwargs)
        self.ref_point = solver_kwargs["ref_point"].to(**tkwargs)
        self.X_init, self.Y_init = (
            self.X_init.to(**tkwargs),
            self.Y_init.to(**tkwargs),
        )
        if negate:
            self.Y_init *= -1
            self.ref_point *= -1
        self.output_size = output_size

    def _sample_data(self, X_init, Y_init, train_gp_data_size) -> Tuple[Tensor, Tensor]:
        indices_select = get_N_nondominated_index(Y_init, train_gp_data_size)
        Y_init = Y_init[indices_select]
        X_init = X_init[indices_select]
        return torch.tensor(X_init), torch.tensor(Y_init)

    def _get_model(self, train_x, train_obj):
        train_x = normalize(train_x, self.bounds)
        model = SingleTaskGP(train_x, train_obj)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model

    def run(self) -> ndarray:
        """
        return:
             ret: (output_size, D) data decision variable with one BO iteration with output_size batches.
        """
        MC_SAMPLES = 128
        RAW_SAMPLES = 256
        NUM_RESTARTS = 10
        standard_bounds = torch.zeros(2, self.dim, **tkwargs)
        standard_bounds[1] = 1

        model = self._get_model(self.X_init, self.Y_init)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([MC_SAMPLES]))
        with torch.no_grad():
            pred = model.posterior(normalize(self.X_init, self.bounds)).mean
        partitioning = FastNondominatedPartitioning(
            ref_point=torch.zeros_like(
                self.ref_point, device=self.ref_point.device, dtype=self.ref_point.dtype
            ),
            Y=pred,
        )
        acq_func = qNoisyExpectedHypervolumeImprovement(
            model=model,
            ref_point=self.ref_point,
            X_baseline=normalize(self.X_init, self.bounds),
            partitioning=partitioning,
            sampler=sampler,
        )

        candidates, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=standard_bounds,
            q=self.output_size,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
            options={"batch_limit": 10, "maxiter": 200},
            sequential=True,
        )

        candidates = unnormalize(candidates.detach(), bounds=self.bounds)
        return candidates.cpu().numpy()


# ---- end of the copied class ----


class SharedModelMOBO(MOBOContinuous):
    """Fit the GP once for all optimization seeds of one offline dataset."""

    _model = None

    def _get_model(self, train_x, train_obj):
        if self._model is None:
            self._model = super()._get_model(train_x, train_obj)
        return self._model


def upstream_min_max(values: np.ndarray) -> BoundsScaler:
    """Min-max statistics of the given rows, as ``DatasetBuilder.normalize_y``.

    A constant column keeps its values instead of dividing by zero.
    """

    values = np.asarray(values, dtype=float)
    lower = values.min(axis=0)
    span = values.max(axis=0) - lower
    return BoundsScaler(lower=lower, span=np.where(span == 0.0, 1.0, span))


@dataclass
class OfficialMoboPredictor:
    solver: SharedModelMOBO
    x_scaler: BoundsScaler
    y_scaler: BoundsScaler
    lower: np.ndarray
    upper: np.ndarray
    # Turns designs into the variables of the GP, the logits of a logits task.
    encode: Any = None

    @property
    def baseline_x(self):
        return self.solver.X_init

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.encode is not None:
            x = self.encode(x)
        scaled = torch.as_tensor(self.x_scaler.transform(_matrix(x, "x")), **tkwargs)
        model = self.solver._get_model(self.solver.X_init, self.solver.Y_init)
        with torch.no_grad():
            mean = model.posterior(normalize(scaled, self.solver.bounds)).mean
        # The GP is trained on negated normalized objectives.
        return self.y_scaler.inverse(-mean.cpu().numpy())


def fit_mobo_predictor(
    data: dict[str, np.ndarray],
    mobo_config: dict[str, Any],
    model_seed: int,
    device,
    x_lower: np.ndarray,
    x_upper: np.ndarray,
    nadir_point: np.ndarray,
    output_size: int,
    dataset_range: tuple[np.ndarray, np.ndarray] | None = None,
    task_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> OfficialMoboPredictor:
    """Fit the GP of upstream ``MOBOContinuous`` on the offline rows.

    ``x_lower`` and ``x_upper`` bound the variables of the GP, the designs or
    their logits.  ``dataset_range`` is the pair ``(x_min, x_max)`` of
    upstream's dataset, the minimum and maximum of its training and test
    designs.  Upstream's ``experiment.py`` normalizes the designs with it
    before the solver and maps the candidates back with it afterwards;
    ``keep_upstream_normalization`` needs it.  ``task_bounds`` is the pair
    ``(task.xl, task.xu)`` that upstream hands to the solver, when it is not
    ``(x_lower, x_upper)``.
    """

    tkwargs["device"] = torch.device(device)
    set_seed(model_seed)
    x_train = _matrix(data["X_train"], "X_train")
    y_train = _matrix(data["y_train"], "y_train")
    lower = np.asarray(x_lower, dtype=float).reshape(-1)
    upper = np.asarray(x_upper, dtype=float).reshape(-1)
    y_scaler = upstream_min_max(y_train)
    nadir = np.asarray(nadir_point, dtype=float).reshape(-1)
    if bool(mobo_config["keep_upstream_normalization"]):
        # As upstream: experiment.py normalizes the designs by the range of
        # the dataset, the solver normalizes them again with the problem
        # bounds, and the reference point stays in raw objective units next
        # to normalized objectives.
        if dataset_range is None:
            raise ValueError(
                "keep_upstream_normalization needs the design range of the upstream dataset."
            )
        x_min = np.asarray(dataset_range[0], dtype=float).reshape(-1)
        x_max = np.asarray(dataset_range[1], dtype=float).reshape(-1)
        if x_min.shape != lower.shape or x_max.shape != upper.shape:
            raise ValueError("The dataset range and the problem bounds differ in length.")
        # Upstream divides by ``x_max - x_min`` as it is; a constant column
        # would give NaN there.
        x_scaler = BoundsScaler(
            lower=x_min, span=np.where(x_max > x_min, x_max - x_min, 1.0)
        )
        solver_lower, solver_upper = (lower, upper) if task_bounds is None else task_bounds
        reference = 1.1 * nadir
    else:
        # One normalization, by the box of the problem.
        x_scaler = BoundsScaler.fit(lower, upper)
        solver_lower, solver_upper = np.zeros_like(lower), np.ones_like(upper)
        reference = 1.1 * y_scaler.transform(nadir)

    solver = SharedModelMOBO(
        X_init=torch.Tensor(x_scaler.transform(x_train)).to(**tkwargs),
        Y_init=torch.Tensor(y_scaler.transform(y_train)).to(**tkwargs),
        config=dict(mobo_config),
        solver_kwargs={
            "ref_point": torch.Tensor(reference).to(**tkwargs),
            "xl": solver_lower,
            "xu": solver_upper,
        },
        train_gp_data_size=int(mobo_config["train_gp_data_size"]),
        output_size=int(output_size),
        negate=True,
    )
    solver._get_model(solver.X_init, solver.Y_init)
    return OfficialMoboPredictor(solver, x_scaler, y_scaler, lower, upper)


def optimize_mobo(predictor: OfficialMoboPredictor, opt_seed: int) -> np.ndarray:
    set_seed(opt_seed)
    candidates = predictor.solver.run()
    # experiment.py maps the candidates back with task.denormalize_x, which
    # uses the range of the dataset, and Task.predict clamps continuous
    # designs to the problem bounds.
    raw = predictor.x_scaler.inverse(candidates)
    return np.clip(raw, predictor.lower, predictor.upper)
