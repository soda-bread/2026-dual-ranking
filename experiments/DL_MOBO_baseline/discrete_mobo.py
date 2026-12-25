"""PyMoo 0.6 and BoTorch 0.10 port of Off-MOO's discrete MOBO-Vallina."""

from dataclasses import dataclass

import numpy as np
import torch
from botorch import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.kernels import Kernel
from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood

from experiments.DL_MOBO_baseline.core import (
    Standardizer,
    _matrix,
    _nondominated_training_indices,
    set_seed,
)
from src.discrete_benchmark import PERMUTATION_ASSETS


class OrderKernel(Kernel):
    """Off-MOO order kernel on normalized pairwise order features."""

    has_lengthscale = True

    def __init__(self, dimension):
        super().__init__()
        self.register_buffer("pairs", torch.triu_indices(dimension, dimension, offset=1))

    def forward(self, x1, x2, diag=False, **kwargs):
        left, right = self.pairs
        a = (x1[..., left] > x1[..., right]).to(x1.dtype)
        b = (x2[..., left] > x2[..., right]).to(x2.dtype)
        # Squared distance between the upstream +/-1 order features,
        # divided by the number of pairs. Avoid a rows-by-rows-by-pairs array.
        if diag:
            distance = 4.0 * (a != b).to(a.dtype).mean(dim=-1)
            return torch.exp(-self.lengthscale.squeeze(-1) * distance)
        distance = torch.cdist(a, b).square() * (4.0 / len(left))
        return torch.exp(-self.lengthscale * distance)


class TransformedCategoricalKernel(Kernel):
    """Off-MOO non-ARD categorical kernel with broadcastable GP batches."""

    has_lengthscale = True

    def forward(self, x1, x2, diag=False, **kwargs):
        if diag:
            difference = (x1 != x2).to(x1.dtype).mean(dim=-1)
            return torch.exp(-self.lengthscale.squeeze(-1) * difference)
        difference = (x1.unsqueeze(-2) != x2.unsqueeze(-3)).to(x1.dtype).mean(dim=-1)
        return torch.exp(-self.lengthscale * difference)


@dataclass
class DiscreteMoboPredictor:
    model: torch.nn.Module
    y_scaler: Standardizer
    baseline_x: torch.Tensor

    def _posterior(self, x):
        tensor = torch.as_tensor(x, dtype=self.baseline_x.dtype, device=self.baseline_x.device)
        return self.model.posterior(tensor)

    @torch.no_grad()
    def predict(self, x):
        x = _matrix(x, "x")
        # Test pools contain up to 45,000 rows. Bound the kernel work arrays.
        means = [
            self._posterior(x[start:start + 1024]).mean.cpu().numpy()
            for start in range(0, len(x), 1024)
        ]
        return self.y_scaler.inverse(np.concatenate(means, axis=0))

    @torch.no_grad()
    def lower_confidence_bound(self, x):
        posterior = self._posterior(x)
        return (posterior.mean - 0.2 * posterior.variance.sqrt()).cpu().numpy()


def fit_discrete_mobo_predictor(problem, data, config, model_seed, device):
    set_seed(model_seed)
    x_train = _matrix(data["X_train"], "X_train")
    y_train = _matrix(data["y_train"], "y_train")
    limit = config.get("train_gp_data_size")
    indices = (
        np.arange(len(y_train))
        if limit is None
        else _nondominated_training_indices(y_train, int(limit))
    )
    y_scaler = Standardizer.fit(y_train)
    x = torch.as_tensor(x_train[indices], dtype=torch.double, device=device)
    y = torch.as_tensor(y_scaler.transform(y_train[indices]), dtype=x.dtype, device=device)

    if problem in PERMUTATION_ASSETS:
        models = []
        for target in y.split(1, dim=-1):
            models.append(SingleTaskGP(
                x, target, train_Yvar=torch.full_like(target, 0.01**2),
                covar_module=OrderKernel(x.shape[1]),
            ))
        model = ModelListGP(*models)
        likelihood = SumMarginalLogLikelihood(model.likelihood, model)
    else:
        model = SingleTaskGP(
            x, y, train_Yvar=torch.full_like(y, 0.01),
            covar_module=TransformedCategoricalKernel(),
        )
        likelihood = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(likelihood)
    model.eval()
    return DiscreteMoboPredictor(model, y_scaler, x)
