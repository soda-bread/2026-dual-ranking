import copy
import contextlib
import io
import inspect
import logging
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import traceback
import types
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_MPL_CACHE = REPO_ROOT / ".venv" / "cache" / "matplotlib"
if (REPO_ROOT / ".venv").is_dir():
    PROJECT_MPL_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_MPL_CACHE))

TABPFN_CONFIG_PATH = REPO_ROOT / "experiments" / "config.yaml"
_TABPFN_CONFIG_TOKENS = None
_TABPFN_CONFIG_NAMES = (
    "tabpfn_primary_api_key",
    "tabpfn_fallback_api_key",
    "tabpfn_fallback_api_key_2",
)
_TABPFN_ENV_NAMES = (
    "TABPFN_PRIMARY_API_KEY",
    "TABPFN_FALLBACK_API_KEY",
    "TABPFN_FALLBACK_API_KEY_2",
    "TABPFN_TOKEN",
)


def _tabpfn_config_tokens():
    global _TABPFN_CONFIG_TOKENS
    if _TABPFN_CONFIG_TOKENS is not None:
        return _TABPFN_CONFIG_TOKENS
    try:
        import yaml
        with TABPFN_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    except ImportError:
        config = {}
        for raw_line in TABPFN_CONFIG_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            for name in _TABPFN_CONFIG_NAMES:
                prefix = f"{name}:"
                if line.startswith(prefix):
                    config[name] = line[len(prefix):].strip().strip("\"'")
    environment_tokens = [
        os.getenv(name, "").strip()
        for name in _TABPFN_ENV_NAMES
        if os.getenv(name, "").strip()
    ]
    config_tokens = [
        str(config.get(name, "")).strip()
        for name in _TABPFN_CONFIG_NAMES
        if str(config.get(name, "")).strip()
    ]
    tokens = tuple(
        dict.fromkeys(
            environment_tokens + config_tokens
        )
    )
    if not tokens:
        raise RuntimeError(
            "Set TABPFN_PRIMARY_API_KEY (and optional fallback environment "
            "variables) before running TabPFN."
        )
    _TABPFN_CONFIG_TOKENS = tokens
    return _TABPFN_CONFIG_TOKENS


_TABPFN_ACTIVE_TOKEN = None
_TABPFN_EXHAUSTED_TOKENS = set()


def _set_tabpfn_token(token=None):
    global _TABPFN_ACTIVE_TOKEN
    token = token or _tabpfn_config_tokens()[0]
    os.environ["TABPFN_TOKEN"] = token
    _TABPFN_ACTIVE_TOKEN = token
    return token


def _is_tabpfn_limit_error(error):
    markers = (
        "429", "too many requests", "rate limit", "quota", "usage limit",
        "api limit", "limit reached", "reached your limit", "credit limit",
        "credits exhausted", "resource exhausted",
    )
    seen = set()
    current = error
    messages = []
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        messages.append(f"{type(current).__name__}: {current}".lower())
        for attribute in ("status_code", "status", "code"):
            if str(getattr(current, attribute, "")) == "429":
                return True
        current = current.__cause__ or current.__context__
    text = "\n".join(messages)
    return any(marker in text for marker in markers)


def _mark_tabpfn_token_exhausted(token):
    _TABPFN_EXHAUSTED_TOKENS.add(token)


def _safe_std_from_variance(y_var):
    y_var = np.asarray(y_var, dtype=float)
    return np.sqrt(np.maximum(y_var, 0.0))


def _require_gpy():
    # Older GPy versions import LinAlgError from the private module path
    # numpy.linalg.linalg, which was removed by newer NumPy releases.
    sys.modules.setdefault("numpy.linalg.linalg", np.linalg)
    try:
        import GPy
    except ImportError as err:
        raise ImportError(
            "GPy is required for GPR_RBF/GPR_Matern. "
            "Install the repository environment with "
            "`python3.11 scripts/setup_environment.py`."
        ) from err
    return GPy


# Model: GPR_RBF
class GPR_RBF:
    def __init__(self):
        self.model = None

    def fit(self, X, y):
        GPy = _require_gpy()
        y = y.reshape(-1, 1)
        kernel = GPy.kern.RBF(input_dim=X.shape[1],ARD=True)
        self.model = GPy.models.GPRegression(X, y, kernel, normalizer=True)
        self.model.optimize(messages=False)

    def fit_high_bias_variance(self, X, y, lengthscale_weight):
        GPy = _require_gpy()
        y = y.reshape(-1, 1)
        kernel = GPy.kern.RBF(input_dim=X.shape[1], ARD=True)
        self.model = GPy.models.GPRegression(X, y, kernel, normalizer=True)
        self.model.optimize(messages=False)

        optimized_noise = float(self.model.Gaussian_noise.variance.values[0])
        kernel = GPy.kern.RBF(
            input_dim=X.shape[1],
            ARD=True,
            variance=kernel.variance,
            lengthscale=kernel.lengthscale * lengthscale_weight)
        self.model = GPy.models.GPRegression(X, y, kernel, normalizer=True)
        self.model.Gaussian_noise.variance = optimized_noise

    def predict(self, X):
        """Predict the latent function and epistemic standard deviation."""
        y_mean, y_var = self.model.predict(X, include_likelihood=False)
        y_std = _safe_std_from_variance(y_var)
        return y_mean.flatten(), y_std.flatten()

    def predict_noiseless(self, X):
        """Backward-compatible alias for the default epistemic prediction."""
        return self.predict(X)


class GPR_Matern:
    def __init__(self):
        self.model = None

    def fit(self, X, y):
        GPy = _require_gpy()
        y = y.reshape(-1, 1)
        kernel = GPy.kern.Matern52(input_dim=X.shape[1], ARD=True)
        self.model = GPy.models.GPRegression(X, y, kernel, normalizer=True)
        self.model.optimize(messages=False)

    def predict(self, X):
        """Predict the latent function and epistemic standard deviation."""
        y_mean, y_var = self.model.predict(X, include_likelihood=False)
        y_std = _safe_std_from_variance(y_var)
        return y_mean.flatten(), y_std.flatten()

    def predict_noiseless(self, X):
        """Backward-compatible alias for the default epistemic prediction."""
        return self.predict(X)


def gpr_pred_mean_std(model_f1, model_f2, X_test, verbose=True):
    mean_f1, std_f1 = model_f1.predict(X_test)
    mean_f2, std_f2 = model_f2.predict(X_test)

    mean_f1 = np.asarray(mean_f1).reshape(-1)
    std_f1 = np.asarray(std_f1).reshape(-1)
    mean_f2 = np.asarray(mean_f2).reshape(-1)
    std_f2 = np.asarray(std_f2).reshape(-1)

    pred_mean = np.stack([mean_f1, mean_f2], axis=1)
    pred_std = np.stack([std_f1, std_f2], axis=1)

    return pred_mean, pred_std, mean_f1, std_f1, mean_f2, std_f2


def _ensure_pkg_resources_compatibility():
    """Provide the metadata view required by AutoGluon on setuptools >= 81."""

    try:
        import pkg_resources  # noqa: F401
        return
    except ImportError:
        pass

    from importlib.metadata import distributions

    by_key = {}
    for distribution in distributions():
        name = str(distribution.metadata.get("Name") or "").strip()
        if name:
            by_key[name.lower().replace("_", "-")] = types.SimpleNamespace(
                version=distribution.version
            )
    module = types.ModuleType("pkg_resources")
    module.working_set = types.SimpleNamespace(by_key=by_key)
    sys.modules["pkg_resources"] = module


def _fit_pruned_qr_worker(
    connection,
    X_train,
    y_train,
    model_dir,
    quantile_levels,
    random_state,
    num_cpus,
    num_gpus,
):
    """Fit one target in isolation and keep only the selected predictor graph."""

    try:
        _ensure_pkg_resources_compatibility()
        from autogluon.tabular import TabularPredictor

        logging.getLogger("autogluon").setLevel(logging.ERROR)
        train_df = pd.DataFrame(
            X_train, columns=[f"x{i}" for i in range(X_train.shape[1])]
        )
        train_df["target"] = y_train
        model = TabularPredictor(
            label="target",
            problem_type="quantile",
            quantile_levels=quantile_levels,
            path=model_dir,
            verbosity=0,
        )
        with threadpool_limits(limits=num_cpus):
            model.fit(
                train_data=train_df,
                verbosity=0,
                excluded_model_types=["CAT"],
                ag_args_fit={"random_state": random_state},
                num_cpus=num_cpus,
                num_gpus=num_gpus,
            )
        model.delete_models(models_to_keep="best", dry_run=False)
        connection.send((True, ""))
    except BaseException as error:  # pragma: no cover - child-process path
        connection.send(
            (False, f"{type(error).__name__}: {error}\n{traceback.format_exc()}")
        )
    finally:
        connection.close()


def autogluon_qr_fit_path(
    X_train,
    y_train,
    quantile_levels=None,
    random_state=42,
    num_cpus=1,
    num_gpus=0,
):
    """Fit one formal QR target in isolation and return its model directory."""

    if quantile_levels is None:
        quantile_levels = [0.5, 0.8, 0.9, 0.95]
    num_cpus = int(num_cpus)
    num_gpus = int(num_gpus)
    if num_cpus < 1:
        raise ValueError("AutoGluon QR num_cpus must be at least 1.")
    if num_gpus < 0:
        raise ValueError("AutoGluon QR num_gpus must be non-negative.")

    model_dir = tempfile.mkdtemp(prefix="autogluon_qr_")
    context = mp.get_context("spawn")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_fit_pruned_qr_worker,
        args=(
            child_connection,
            np.asarray(X_train, dtype=float),
            np.asarray(y_train, dtype=float).reshape(-1),
            model_dir,
            list(quantile_levels),
            int(random_state),
            num_cpus,
            num_gpus,
        ),
    )
    try:
        process.start()
        child_connection.close()
        # Drain the pipe before joining. A long worker error can fill it.
        try:
            result = parent_connection.recv()
        except EOFError:
            result = None
        process.join()
    except BaseException:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        shutil.rmtree(model_dir, ignore_errors=True)
        raise
    finally:
        parent_connection.close()
        child_connection.close()

    if process.exitcode != 0 or result is None or not result[0]:
        shutil.rmtree(model_dir, ignore_errors=True)
        message = result[1] if result is not None else (
            f"AutoGluon QR fit process exited with code {process.exitcode}"
        )
        raise RuntimeError(message)
    return model_dir


def autogluon_qr_load_path(model_dir):
    """Load a fitted QR predictor and attach its temporary-directory cleanup."""

    _ensure_pkg_resources_compatibility()
    from autogluon.tabular import TabularPredictor

    model_dir = str(model_dir)
    try:
        model = TabularPredictor.load(model_dir)
    except BaseException:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise
    model._experiment_cleanup_finalizer = weakref.finalize(
        model, shutil.rmtree, model_dir, True
    )
    return model


def autogluon_qr_fit_predict(
    X_train,
    y_train,
    X_test=None,
    quantile_levels=None,
    random_state=42,
    num_cpus=1,
    num_gpus=0,
):
    """Fit a quantile predictor and optionally predict on the supplied rows."""
    if quantile_levels is None:
        quantile_levels = [0.5, 0.8, 0.9, 0.95]

    num_cpus = int(num_cpus)
    num_gpus = int(num_gpus)
    if num_cpus < 1:
        raise ValueError("AutoGluon QR num_cpus must be at least 1.")
    if num_gpus < 0:
        raise ValueError("AutoGluon QR num_gpus must be non-negative.")

    # Tiny arrays are used by resource-contract unit tests and are too small
    # for AutoGluon's internal validation split.  Keep the ordinary in-process
    # path for them; formal experiments always have at least 50 rows.
    if len(X_train) < 10:
        from autogluon.tabular import TabularPredictor

        logging.getLogger("autogluon").setLevel(logging.ERROR)
        train_df = pd.DataFrame(
            X_train, columns=[f"x{i}" for i in range(X_train.shape[1])]
        )
        train_df["target"] = y_train
        model_dir = tempfile.mkdtemp(prefix="autogluon_qr_")
        model = TabularPredictor(
            label="target",
            problem_type="quantile",
            quantile_levels=quantile_levels,
            path=model_dir,
            verbosity=0,
        )
        model._experiment_cleanup_finalizer = weakref.finalize(
            model, shutil.rmtree, model_dir, True
        )
        with threadpool_limits(limits=num_cpus):
            model.fit(
                train_data=train_df,
                verbosity=0,
                excluded_model_types=["CAT"],
                ag_args_fit={"random_state": random_state},
                num_cpus=num_cpus,
                num_gpus=num_gpus,
            )
    else:
        model_dir = autogluon_qr_fit_path(
            X_train,
            y_train,
            quantile_levels=quantile_levels,
            random_state=random_state,
            num_cpus=num_cpus,
            num_gpus=num_gpus,
        )
        model = autogluon_qr_load_path(model_dir)

    quantile_pred = None if X_test is None else autogluon_qr_predict(model, X_test)
    return quantile_pred, model


def autogluon_qr_predict(model, X):
    test_df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    pred = model.predict(test_df)
    pred.columns = [f"y_q{q}" for q in pred.columns]
    return pred


def qr_prediction_mean_std(prediction):
    """Convert a QR prediction frame to median and q90-based std proxy."""

    from src.uncertainty import gaussian_upper_scale

    mean = np.asarray(prediction["y_q0.5"], dtype=float).reshape(-1)
    q90 = np.asarray(prediction["y_q0.9"], dtype=float).reshape(-1)
    std = np.maximum(q90 - mean, 0.0) / gaussian_upper_scale(0.90)
    return mean, std


def autogluon_qr_mean_std(model, X):
    """Return QR median and a non-negative q90-based std proxy."""

    return qr_prediction_mean_std(autogluon_qr_predict(model, X))


def autogluon_qr_pred_mean_quantiles(model_f1, model_f2, X_test, verbose=True):
    pred_y1 = autogluon_qr_predict(model_f1, X_test)
    pred_y2 = autogluon_qr_predict(model_f2, X_test)

    mean_q = np.stack([pred_y1["y_q0.5"].values, pred_y2["y_q0.5"].values], axis=1)
    q80 = np.stack([pred_y1["y_q0.8"].values, pred_y2["y_q0.8"].values], axis=1)
    q90 = np.stack([pred_y1["y_q0.9"].values, pred_y2["y_q0.9"].values], axis=1)
    q95 = np.stack([pred_y1["y_q0.95"].values, pred_y2["y_q0.95"].values], axis=1)

    if verbose:
        print("[QR] y_q50\n", mean_q[:5])
        print("[QR] y_q80\n", q80[:5])
        print("[QR] y_q90\n", q90[:5])
        print("[QR] y_q95\n", q95[:5])

    return mean_q, q80, q90, q95


def autogluon_fit_predict(
    X_train,
    y_train,
    X_test,
    hyperparameters=None,
    fit_kwargs=None,
    random_state=42,
):
    from autogluon.tabular import TabularPredictor

    train_df = pd.DataFrame(X_train, columns=[f"x{i}" for i in range(X_train.shape[1])])
    train_df["target"] = y_train
    fit_kwargs = {} if fit_kwargs is None else dict(fit_kwargs)
    fit_kwargs.setdefault("excluded_model_types", ["CAT"])

    model_dir = tempfile.mkdtemp(prefix="autogluon_regression_")
    model = TabularPredictor(
        label="target",
        problem_type="regression",
        path=model_dir,
    )
    model._experiment_cleanup_finalizer = weakref.finalize(
        model, shutil.rmtree, model_dir, True
    )
    model.fit(
        train_data=train_df,
        hyperparameters=hyperparameters,
        verbosity=0,
        ag_args_fit={"random_state": random_state},
        **fit_kwargs,
    )

    pred = autogluon_predict(model, X_test)
    return pred, model


def autogluon_predict(model, X):
    test_df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    return np.asarray(model.predict(test_df), dtype=float).reshape(-1)


def autogluon_pred_mean(model_f1, model_f2, X_test):
    mean_f1 = autogluon_predict(model_f1, X_test)
    mean_f2 = autogluon_predict(model_f2, X_test)
    return np.stack([mean_f1, mean_f2], axis=1)


def _require_tabpfn(token=None):
    token = _set_tabpfn_token(token)
    try:
        from tabpfn_client import TabPFNRegressor, set_access_token
    except ImportError as err:
        raise ImportError(
            "tabpfn-client is required for TabPFN-3 surrogate models. "
            "Install it with `pip install tabpfn-client`, then restart the runtime before continuing."
        ) from err
    set_access_token(token)
    return TabPFNRegressor


def tabpfn_fit_predict(X_train, y_train, X_test, random_state=42):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).reshape(-1)
    tokens = tuple(
        token for token in _tabpfn_config_tokens()
        if token not in _TABPFN_EXHAUSTED_TOKENS
    )
    if not tokens:
        raise RuntimeError("All configured TabPFN API keys have reached their limits")
    last_limit_error = None
    for token in tokens:
        try:
            TabPFNRegressor = _require_tabpfn(token)
            try:
                constructor_parameters = inspect.signature(
                    TabPFNRegressor
                ).parameters
            except (TypeError, ValueError):
                constructor_parameters = {}
            constructor_kwargs = {}
            if "random_state" in constructor_parameters:
                constructor_kwargs["random_state"] = int(random_state)
            elif "seed" in constructor_parameters:
                constructor_kwargs["seed"] = int(random_state)
            model = TabPFNRegressor(**constructor_kwargs)
            model._experiment_model_seed = int(random_state)
            model.fit(X_train, y_train)
        except Exception as error:
            if not _is_tabpfn_limit_error(error):
                raise
            _mark_tabpfn_token_exhausted(token)
            last_limit_error = error
            continue
        pred = tabpfn_predict(model, X_test)
        return pred, model
    raise last_limit_error


def tabpfn_predict(model, X):
    X = np.asarray(X, dtype=float)
    configured_tokens = _tabpfn_config_tokens()
    active_token = _TABPFN_ACTIVE_TOKEN or configured_tokens[0]
    try:
        start = configured_tokens.index(active_token)
    except ValueError:
        start = 0
    tokens = tuple(
        token for token in configured_tokens[start:]
        if token not in _TABPFN_EXHAUSTED_TOKENS
    )
    if not tokens:
        raise RuntimeError("All configured TabPFN API keys have reached their limits")
    last_limit_error = None
    for token in tokens:
        try:
            _require_tabpfn(token)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return np.asarray(model.predict(X), dtype=float).reshape(-1)
        except Exception as error:
            if not _is_tabpfn_limit_error(error):
                raise
            _mark_tabpfn_token_exhausted(token)
            last_limit_error = error
    raise last_limit_error


def tabpfn_pred_mean(model_f1, model_f2, X_test):
    mean_f1 = tabpfn_predict(model_f1, X_test)
    mean_f2 = tabpfn_predict(model_f2, X_test)
    return np.stack([mean_f1, mean_f2], axis=1)


def _require_pyro():
    try:
        import torch
        import torch.nn as nn
        from torch.distributions import constraints
        import pyro
        import pyro.distributions as dist
        from pyro.infer import Predictive, SVI, Trace_ELBO
        from pyro.infer.autoguide import AutoDiagonalNormal
        from pyro.nn import PyroModule, PyroSample
        from pyro.optim import Adam
    except ImportError as err:
        raise ImportError(
            "PyTorch and pyro-ppl are required for BNNRegressor. "
            "Install pyro-ppl, then restart the runtime before continuing."
        ) from err
    return {
        "torch": torch,
        "nn": nn,
        "constraints": constraints,
        "pyro": pyro,
        "dist": dist,
        "Predictive": Predictive,
        "SVI": SVI,
        "Trace_ELBO": Trace_ELBO,
        "AutoDiagonalNormal": AutoDiagonalNormal,
        "Adam": Adam,
        "PyroModule": PyroModule,
        "PyroSample": PyroSample,
    }


def _build_bayesian_network(
    modules,
    in_dim,
    hidden,
    prior_scale,
    fixed_sigma,
):
    torch = modules["torch"]
    nn = modules["nn"]
    dist = modules["dist"]
    PyroModule = modules["PyroModule"]
    PyroSample = modules["PyroSample"]
    constraints = modules["constraints"]
    if isinstance(hidden, (tuple, list)):
        if len(hidden) != 2:
            raise ValueError("BNN hidden must be an int or a two-element sequence.")
        hidden_1, hidden_2 = (int(hidden[0]), int(hidden[1]))
    else:
        hidden_1 = hidden_2 = int(hidden)
    if hidden_1 <= 0 or hidden_2 <= 0:
        raise ValueError("BNN hidden layer sizes must be positive.")
    if fixed_sigma <= 0:
        raise ValueError("BNN fixed_sigma must be positive because it initializes obs_sigma.")

    def bayesian_linear(inputs, outputs):
        layer = PyroModule[nn.Linear](inputs, outputs)
        layer.register_buffer("prior_loc", torch.tensor(0.0))
        layer.register_buffer("prior_scale", torch.tensor(float(prior_scale)))
        layer.weight = PyroSample(
            lambda module: dist.Normal(module.prior_loc, module.prior_scale)
            .expand([outputs, inputs]).to_event(2)
        )
        layer.bias = PyroSample(
            lambda module: dist.Normal(module.prior_loc, module.prior_scale)
            .expand([outputs]).to_event(1)
        )
        return layer

    class BayesianNeuralNetwork(PyroModule):
        def __init__(self):
            super().__init__()
            self.fc1 = bayesian_linear(in_dim, hidden_1)
            self.fc2 = bayesian_linear(hidden_1, hidden_2)
            self.out = bayesian_linear(hidden_2, 1)

        def forward(self, x, y=None):
            x = torch.tanh(self.fc1(x))
            x = torch.tanh(self.fc2(x))
            mean = self.out(x).squeeze(-1)
            obs_sigma = modules["pyro"].param(
                "obs_sigma",
                torch.tensor(float(fixed_sigma), dtype=mean.dtype, device=mean.device),
                constraint=constraints.positive,
            )
            modules["pyro"].deterministic("mean", mean)
            with modules["pyro"].plate("data", x.shape[0]):
                modules["pyro"].sample(
                    "obs",
                    dist.Normal(mean, obs_sigma),
                    obs=y,
                )
            return mean

    return BayesianNeuralNetwork()


class BNNRegressor:
    """SVI-trained Bayesian neural-network regressor with posterior quantiles."""

    def __init__(
        self,
        hidden=16,
        lr=1e-3,
        max_steps=50000,
        prediction_samples=100,
        prior_scale=0.5,
        fixed_sigma=1e-3,
        random_state=42,
        device=None,
        verbose=False,
    ):
        if isinstance(hidden, (tuple, list)):
            if len(hidden) != 2:
                raise ValueError("BNN hidden must be an int or a two-element sequence.")
            self.hidden = (int(hidden[0]), int(hidden[1]))
        else:
            self.hidden = int(hidden)
        self.lr = float(lr)
        self.max_steps = int(max_steps)
        self.prediction_samples = int(prediction_samples)
        self.prior_scale = float(prior_scale)
        self.fixed_sigma = float(fixed_sigma)
        self.random_state = int(random_state)
        self.device_name = device
        self.verbose = bool(verbose)
        self.model = None
        self.guide = None
        self.param_store_state = None
        self.target_scaler = StandardScaler()

    def __deepcopy__(self, memo):
        # pymoo deep-copies optimization problems. The fitted Pyro network and
        # variational tensors are read-only during prediction, so sharing them
        # avoids copying local Pyro classes or large parameter stores.
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        result = object.__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name in ("model", "guide", "param_store_state"):
                setattr(result, name, value)
            else:
                setattr(result, name, copy.deepcopy(value, memo))
        return result

    def _torch_rng_devices(self):
        if self.device.type != "cuda":
            return []
        return [self.device.index if self.device.index is not None else 0]

    def fit(
        self,
        X,
        y,
        *,
        validation_data=None,
        validation_interval=100,
        validation_patience=20,
        min_validation_steps=2000,
        validation_samples=32,
    ):
        modules = _require_pyro()
        torch = modules["torch"]
        pyro = modules["pyro"]
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if y.shape[0] != X.shape[0]:
            raise ValueError("X and y must have the same number of rows.")
        if X.shape[0] < 2:
            raise ValueError("BNNRegressor needs at least two training samples.")

        self.target_scaler.fit(y.reshape(-1, 1))
        y_scaled = self.target_scaler.transform(y.reshape(-1, 1)).reshape(-1)

        validation_enabled = validation_data is not None
        if validation_enabled:
            X_validation, y_validation = validation_data
            X_validation = np.asarray(X_validation, dtype=np.float32)
            y_validation = np.asarray(y_validation, dtype=np.float32).reshape(-1)
            if X_validation.ndim != 2 or X_validation.shape[1] != X.shape[1]:
                raise ValueError("Validation X must match the training feature shape.")
            if len(X_validation) != len(y_validation) or len(X_validation) == 0:
                raise ValueError("Validation X and y must be non-empty and aligned.")
            validation_interval = int(validation_interval)
            validation_patience = int(validation_patience)
            min_validation_steps = int(min_validation_steps)
            validation_samples = int(validation_samples)
            if validation_interval < 1:
                raise ValueError("validation_interval must be positive.")
            if validation_patience < 1:
                raise ValueError("validation_patience must be positive.")
            if min_validation_steps < 1 or min_validation_steps > self.max_steps:
                raise ValueError(
                    "min_validation_steps must be between 1 and max_steps."
                )
            if validation_samples < 1:
                raise ValueError("validation_samples must be positive.")
            y_validation_scaled = self.target_scaler.transform(
                y_validation.reshape(-1, 1)
            ).reshape(-1)

        self.device = torch.device(
            self.device_name
            if self.device_name is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_scaled, dtype=torch.float32, device=self.device)
        if validation_enabled:
            X_validation_tensor = torch.tensor(
                X_validation, dtype=torch.float32, device=self.device
            )
            y_validation_tensor = torch.tensor(
                y_validation_scaled, dtype=torch.float32, device=self.device
            )
        param_store = pyro.get_param_store()

        with torch.random.fork_rng(devices=self._torch_rng_devices()):
            torch.manual_seed(self.random_state)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(self.random_state)
            with param_store.scope() as param_store_state:
                self.model = _build_bayesian_network(
                    modules,
                    in_dim=X.shape[1],
                    hidden=self.hidden,
                    prior_scale=self.prior_scale,
                    fixed_sigma=self.fixed_sigma,
                ).to(self.device)
                self.guide = modules["AutoDiagonalNormal"](self.model)
                optimizer = modules["Adam"]({"lr": self.lr})
                svi = modules["SVI"](
                    self.model,
                    self.guide,
                    optimizer,
                    loss=modules["Trace_ELBO"](),
                )

                best_validation_loss = np.inf
                best_validation_step = None
                validation_checks = 0
                checks_without_improvement = 0
                stopped_early = False
                completed_steps = 0
                for step in range(1, self.max_steps + 1):
                    loss = svi.step(X_tensor, y_tensor)
                    completed_steps = step
                    if self.verbose and step % 1000 == 0:
                        print(f"[{step}] train ELBO={loss:.2e}")

                    should_validate = (
                        validation_enabled
                        and step >= min_validation_steps
                        and (
                            step % validation_interval == 0
                            or step == self.max_steps
                        )
                    )
                    if not should_validate:
                        continue
                    # Use common random numbers at every checkpoint so changes
                    # in validation MSE reflect model training rather than a
                    # fresh Monte Carlo draw from the variational posterior.
                    with torch.random.fork_rng(devices=self._torch_rng_devices()):
                        validation_seed = self.random_state + 104729
                        torch.manual_seed(validation_seed)
                        if self.device.type == "cuda":
                            torch.cuda.manual_seed_all(validation_seed)
                        predictive = modules["Predictive"](
                            self.model,
                            guide=self.guide,
                            num_samples=validation_samples,
                            return_sites=("mean",),
                        )
                        with torch.no_grad():
                            validation_prediction = predictive(
                                X_validation_tensor
                            )["mean"].mean(dim=0).reshape(-1)
                            validation_loss = float(
                                torch.mean(
                                    (validation_prediction - y_validation_tensor) ** 2
                                ).detach().cpu()
                            )
                    validation_checks += 1
                    if np.isfinite(validation_loss) and validation_loss < best_validation_loss:
                        best_validation_loss = validation_loss
                        best_validation_step = step
                        checks_without_improvement = 0
                    else:
                        checks_without_improvement += 1
                    if checks_without_improvement >= validation_patience:
                        stopped_early = True
                        break

            self.param_store_state = param_store_state
            self.training_steps = int(completed_steps)
            self.best_validation_step = (
                int(best_validation_step)
                if best_validation_step is not None
                else int(completed_steps)
            )
            self.best_validation_loss = (
                float(best_validation_loss)
                if np.isfinite(best_validation_loss)
                else np.nan
            )
            self.validation_checks = int(validation_checks)
            self.stopped_early = bool(stopped_early)
            self.fit_training_size = int(len(X))
        return self

    def _predictive_samples(self, X, num_samples=None):
        if self.model is None or self.guide is None or self.param_store_state is None:
            raise ValueError("Model is not fitted yet.")
        modules = _require_pyro()
        torch = modules["torch"]
        pyro = modules["pyro"]
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        sample_count = self.prediction_samples if num_samples is None else int(num_samples)

        with torch.random.fork_rng(devices=self._torch_rng_devices()):
            torch.manual_seed(self.random_state)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(self.random_state)
            with pyro.get_param_store().scope(self.param_store_state):
                predictive = modules["Predictive"](
                    self.model,
                    guide=self.guide,
                    num_samples=sample_count,
                    return_sites=("mean",),
                )
                with torch.no_grad():
                    samples = predictive(X_tensor)
                    mean_samples = samples["mean"].detach().cpu().numpy()

        mean_samples = self.target_scaler.inverse_transform(
            mean_samples.reshape(-1, 1)
        ).reshape(mean_samples.shape)
        return mean_samples

    def predict_distribution(self, X, num_samples=None):
        # Posterior function samples isolate epistemic uncertainty. Observation
        # samples would additionally contain the learned likelihood noise.
        mean_samples = self._predictive_samples(X, num_samples=num_samples)
        predictions = (
            mean_samples.mean(axis=0),
            mean_samples.std(axis=0),
            np.percentile(mean_samples, 80, axis=0),
            np.percentile(mean_samples, 90, axis=0),
            np.percentile(mean_samples, 95, axis=0),
        )
        return tuple(np.asarray(values).reshape(-1) for values in predictions)

    def predict(self, X, num_samples=None):
        mean, std, _, _, _ = self.predict_distribution(X, num_samples=num_samples)
        return mean, std

    def predict_quantiles(self, X, num_samples=None):
        mean, _, q80, q90, q95 = self.predict_distribution(X, num_samples=num_samples)
        return mean, q80, q90, q95


def bnn_pred_mean_std(model_f1, model_f2, X_test, verbose=True):
    mean_f1, std_f1 = model_f1.predict(X_test)
    mean_f2, std_f2 = model_f2.predict(X_test)

    mean_f1 = np.asarray(mean_f1).reshape(-1)
    std_f1 = np.asarray(std_f1).reshape(-1)
    mean_f2 = np.asarray(mean_f2).reshape(-1)
    std_f2 = np.asarray(std_f2).reshape(-1)

    pred_mean = np.stack([mean_f1, mean_f2], axis=1)
    pred_std = np.stack([std_f1, std_f2], axis=1)

    if verbose:
        print("[BNN] pred_mean\n", pred_mean[:5])
        print("[BNN] pred_std\n", pred_std[:5])
        print("[BNN] Max pred_std\n", np.max(pred_std, axis=0))

    return pred_mean, pred_std, mean_f1, std_f1, mean_f2, std_f2


def bnn_pred_mean_quantiles(model_f1, model_f2, X_test, verbose=True):
    mean_f1, q80_f1, q90_f1, q95_f1 = model_f1.predict_quantiles(X_test)
    mean_f2, q80_f2, q90_f2, q95_f2 = model_f2.predict_quantiles(X_test)

    mean_f1 = np.asarray(mean_f1).reshape(-1)
    q80_f1 = np.asarray(q80_f1).reshape(-1)
    q90_f1 = np.asarray(q90_f1).reshape(-1)
    q95_f1 = np.asarray(q95_f1).reshape(-1)
    mean_f2 = np.asarray(mean_f2).reshape(-1)
    q80_f2 = np.asarray(q80_f2).reshape(-1)
    q90_f2 = np.asarray(q90_f2).reshape(-1)
    q95_f2 = np.asarray(q95_f2).reshape(-1)

    mean_q = np.stack([mean_f1, mean_f2], axis=1)
    q80 = np.stack([q80_f1, q80_f2], axis=1)
    q90 = np.stack([q90_f1, q90_f2], axis=1)
    q95 = np.stack([q95_f1, q95_f2], axis=1)

    if verbose:
        print("[BNN] mean\n", mean_q[:5])
        print("[BNN] q80\n", q80[:5])
        print("[BNN] q90\n", q90[:5])
        print("[BNN] q95\n", q95[:5])

    return mean_q, q80, q90, q95


def _generate_experiment_data(problem, sample_size, train_seed, test_seed):
    from pymoo.operators.sampling.lhs import LHS
    from src.data import generate_data

    return generate_data(
        problem=problem,
        sample_size=sample_size,
        sampling=LHS(),
        train_seed=train_seed,
        test_size=100,
        test_seed=test_seed,
    )


def train_gpr_models(
    problem,
    sample_size,
    kernel="rbf",
    train_seed=42,
    test_seed=1,
):
    X_train, y_train, X_test, y_test = _generate_experiment_data(
        problem, sample_size, train_seed, test_seed
    )
    model_class = GPR_RBF if str(kernel).lower() == "rbf" else GPR_Matern
    models = []
    for objective_index in range(y_train.shape[1]):
        model = model_class()
        model.fit(X_train, y_train[:, objective_index])
        models.append(model)
    return tuple(models), X_train, y_train, X_test, y_test


def train_autogluon_qr_models(
    problem,
    sample_size,
    train_seed=42,
    test_seed=1,
):
    X_train, y_train, X_test, y_test = _generate_experiment_data(
        problem, sample_size, train_seed, test_seed
    )
    models = tuple(
        autogluon_qr_fit_predict(
            X_train,
            y_train[:, objective_index],
            X_test,
            random_state=train_seed,
        )[1]
        for objective_index in range(y_train.shape[1])
    )
    return models, X_train, y_train, X_test, y_test


def train_bnn_models(
    problem,
    sample_size,
    train_seed=42,
    test_seed=1,
    hidden=16,
    lr=1e-3,
    max_steps=50000,
    fixed_sigma=1e-3,
    prediction_samples=100,
):
    X_train, y_train, X_test, y_test = _generate_experiment_data(
        problem, sample_size, train_seed, test_seed
    )
    models = []
    for objective_index in range(y_train.shape[1]):
        model = BNNRegressor(
            hidden=hidden,
            lr=lr,
            max_steps=max_steps,
            prediction_samples=prediction_samples,
            fixed_sigma=fixed_sigma,
            random_state=train_seed,
        )
        model.fit(X_train, y_train[:, objective_index])
        models.append(model)
    return tuple(models), X_train, y_train, X_test, y_test
