"""Off-MOO's MOBO-Vallina on permutation and sequence tasks.

The models follow ``MOBOPermutation`` and ``MOBOSequence`` in
``off_moo_baselines/mobo/mobo_vallina.py``: the GP training rows, the min-max
objectives, the fixed noise levels, the marginal likelihoods and the lower
confidence bound.  The order kernel computes the upstream kernel function in
vectorized form.  The categorical kernel divides by the number of positions,
a correction of the upstream code, or computes the upstream function (see
their docstrings).
"""

from dataclasses import dataclass

import numpy as np
import torch
from botorch import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from gpytorch.kernels import Kernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood

from experiments.DL_MOBO_baseline.core import BoundsScaler, _matrix, set_seed
from experiments.DL_MOBO_baseline.official_mobo import upstream_min_max
from src.discrete_benchmark import PERMUTATION_ASSETS
from src.off_moo_selection import get_N_nondominated_index


class OrderKernel(Kernel):
    """Off-MOO order kernel on normalized pairwise order features.

    Upstream builds one +/-1 feature per pair of positions in a Python loop
    and exponentiates the squared feature distance.  The same distance is
    computed here from pair indices, which is what makes the 45,000-row test
    pool and 100-position tours affordable.
    """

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
    """Off-MOO non-ARD categorical kernel with broadcastable GP batches.

    ``divide_by_rows=False``, the default of this repository, divides by the
    number of positions, the formula in the upstream docstring:
    ``exp(-lengthscale * (share of differing positions))``, the same kernel
    for every number of rows.  It is a correction of the upstream code.

    ``divide_by_rows=True`` computes the upstream expression,
    ``exp(-lengthscale * (number of differing positions) / x1.shape[1])``.
    The GP is a batch over the objectives, so ``x1`` has the shape
    ``(objectives, rows, positions)`` and the divisor is the number of rows of
    the first argument.  In an upstream run the GP has 256 rows and every
    evaluated population has 256 rows, so the divisor is a constant.  Here
    the row counts differ, and the kernel that is fitted on the GP rows is
    evaluated with another divisor on a population of another size.
    """

    has_lengthscale = True

    def __init__(self, divide_by_rows=False, **kwargs):
        super().__init__(**kwargs)
        self.divide_by_rows = bool(divide_by_rows)

    def _rescale(self, x1):
        """Factor that turns the share of differing positions into the upstream ratio."""

        if not self.divide_by_rows:
            return 1.0
        # Upstream: the count over ``x1.shape[1]`` for inputs of up to three
        # dimensions, and the count itself for inputs of four.
        return x1.shape[-1] / x1.shape[-2] if x1.dim() <= 3 else float(x1.shape[-1])

    def forward(self, x1, x2, diag=False, **kwargs):
        if diag:
            difference = (x1 != x2).to(x1.dtype).mean(dim=-1) * self._rescale(x1)
            return torch.exp(-self.lengthscale.squeeze(-1) * difference)
        difference = (x1.unsqueeze(-2) != x2.unsqueeze(-3)).to(x1.dtype).mean(dim=-1)
        return torch.exp(-self.lengthscale * difference * self._rescale(x1))


@dataclass
class DiscreteMoboPredictor:
    model: torch.nn.Module
    y_scaler: BoundsScaler
    baseline_x: torch.Tensor
    # Rows of one prediction call when the kernel depends on that number (the
    # upstream categorical kernel); None when it does not.
    query_rows: int | None = None

    def _posterior(self, x):
        tensor = torch.as_tensor(x, dtype=self.baseline_x.dtype, device=self.baseline_x.device)
        return self.model.posterior(tensor)

    @torch.no_grad()
    def predict(self, x):
        x = _matrix(x, "x")
        if self.query_rows is None:
            # Test pools contain up to 45,000 rows. Bound the kernel work arrays.
            means = [
                self._posterior(x[start:start + 1024]).mean.cpu().numpy()
                for start in range(0, len(x), 1024)
            ]
            return self.y_scaler.inverse(np.concatenate(means, axis=0))
        # The upstream kernel divides by the rows of the call.  Every call has
        # ``query_rows`` rows, the size of a full population of the search; the
        # last one is filled with copies of its last row, which are dropped.
        means = []
        for start in range(0, len(x), self.query_rows):
            rows = x[start:start + self.query_rows]
            fill = self.query_rows - len(rows)
            if fill:
                rows = np.vstack((rows, np.repeat(rows[-1:], fill, axis=0)))
            mean = self._posterior(rows).mean.cpu().numpy()
            means.append(mean[:len(mean) - fill])
        return self.y_scaler.inverse(np.concatenate(means, axis=0))

    @torch.no_grad()
    def lower_confidence_bound(self, x):
        posterior = self._posterior(x)
        return (posterior.mean - 0.2 * posterior.variance.sqrt()).cpu().numpy()


def upstream_solver_inputs(x, y):
    """Designs and objectives as upstream hands them to its solver.

    ``experiment.py`` builds both with ``torch.Tensor(...)``, a tensor of
    single precision, and converts that tensor to double precision.  The
    solver selects its GP rows and fits the GP on those values.  Integer
    designs are unchanged.  Objectives are rounded to single precision, which
    makes or breaks ties between rows and so decides rows of the last front
    that enters the GP.
    """

    return tuple(
        torch.Tensor(np.asarray(values)).double().numpy() for values in (x, y)
    )


def fit_discrete_mobo_predictor(problem, data, config, model_seed, device, query_rows=None):
    """Fit the GP of upstream MOBO on a permutation or a sequence task.

    ``query_rows`` is the population size of the search.  It is only used
    with the upstream categorical kernel, whose value depends on the number
    of rows of a call (see ``DiscreteMoboPredictor.predict``).
    """

    set_seed(model_seed)
    x_train = _matrix(data["X_train"], "X_train")
    y_train = _matrix(data["y_train"], "y_train")
    # experiment.py: objectives are min-max normalized, designs are not.
    y_scaler = upstream_min_max(y_train)
    # experiment.py: X_init and Y_init, single precision turned into double.
    x_init, y_init = upstream_solver_inputs(x_train, y_scaler.transform(y_train))
    # _sample_data: the best rows in NSGA-II order, selected on those values.
    indices = get_N_nondominated_index(y_init, int(config["train_gp_data_size"]))
    x = torch.as_tensor(x_init[indices], dtype=torch.double, device=device)
    y = torch.as_tensor(y_init[indices], dtype=x.dtype, device=device)

    batch_rows = None
    if problem in PERMUTATION_ASSETS:
        # MOBOPermutation._get_model
        models = []
        for target in y.split(1, dim=-1):
            models.append(SingleTaskGP(
                x, target, train_Yvar=torch.full_like(target, 0.01**2),
                covar_module=OrderKernel(x.shape[1]),
            ))
        model = ModelListGP(*models)
        # Upstream passes a new GaussianLikelihood, which
        # SumMarginalLogLikelihood ignores in favor of each model's own.
        likelihood = SumMarginalLogLikelihood(model.likelihood, model)
    else:
        # MOBOSequence._get_model
        upstream_kernel = bool(config["keep_upstream_categorical_kernel"])
        if upstream_kernel:
            if query_rows is None:
                raise ValueError(
                    "The upstream categorical kernel needs the population size of the search."
                )
            batch_rows = int(query_rows)
        model = SingleTaskGP(
            x, y, train_Yvar=torch.full_like(y, 0.01),
            covar_module=TransformedCategoricalKernel(divide_by_rows=upstream_kernel),
        )
        # As upstream: the kernel is fitted under a new GaussianLikelihood with
        # a free noise level, while predictions use the fixed noise above.
        noise = GaussianLikelihood().to(device=device, dtype=x.dtype)
        likelihood = ExactMarginalLogLikelihood(noise, model).to(device=device, dtype=x.dtype)
    fit_gpytorch_mll(likelihood)
    model.eval()
    return DiscreteMoboPredictor(model, y_scaler, x, batch_rows)
