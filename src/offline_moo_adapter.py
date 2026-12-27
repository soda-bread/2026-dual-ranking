import contextlib
import importlib
import io
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np

from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS, canonical_problem_name


OFFLINE_MOO_OPTIONAL_MODULES = (
    "EvoXBench",
    "MuJoCo",
    "LAMBO",
    "Molecule",
    "BBOPlacement",
)


def suppress_offline_moo_optional_warnings():
    """Hide only warnings for optional task families outside this project."""

    names = "|".join(re.escape(name) for name in OFFLINE_MOO_OPTIONAL_MODULES)
    warnings.filterwarnings(
        "ignore",
        message=rf"Failed to config (?:{names}) module\..*",
        category=UserWarning,
    )


OFFLINE_MOO_PROBLEM_NAMES = {
    "re21": "re21",
    "re21-exact-v0": "re21",
    "re22": "re22",
    "re22-exact-v0": "re22",
    "re23": "re23",
    "re23-exact-v0": "re23",
    "re24": "re24",
    "re24-exact-v0": "re24",
    "re25": "re25",
    "re25-exact-v0": "re25",
    "re31": "re31",
    "re31-exact-v0": "re31",
    "re32": "re32",
    "re32-exact-v0": "re32",
    "re33": "re33",
    "re33-exact-v0": "re33",
    "re34": "re34",
    "re34-exact-v0": "re34",
    "re35": "re35",
    "re35-exact-v0": "re35",
    "re36": "re36",
    "re36-exact-v0": "re36",
    "re37": "re37",
    "re37-exact-v0": "re37",
    "mo-portfolio": "portfolio",
    "mo_portfolio": "portfolio",
    "portfolio": "portfolio",
    "portfolio-exact-v0": "portfolio",
    "molecule": "molecule",
    "molecule-exact-v0": "molecule",
    "vlmop1": "vlmop1",
    "vlmop2": "vlmop2",
    "vlmop3": "vlmop3",
    **{
        name: name
        for name in (
            "zdt1", "zdt2", "zdt3", "zdt4", "zdt6", "omnitest",
            "dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6", "dtlz7",
        )
    },
}


def canonical_offline_moo_problem_name(problem_name):
    key = canonical_problem_name(problem_name)
    if key in DISCRETE_BENCHMARK_PROBLEMS:
        return key
    return OFFLINE_MOO_PROBLEM_NAMES.get(key)


def is_offline_moo_problem(problem_name):
    return canonical_offline_moo_problem_name(problem_name) is not None


def offline_moo_root():
    """Return the repository-owned offline-moo submodule only."""

    root = Path(__file__).resolve().parents[1] / "external" / "offline-moo"
    if not root.exists():
        raise FileNotFoundError(
            f"offline-moo submodule not found at {root}. Run "
            "`git submodule update --init external/offline-moo` from this repository."
        )
    return root


def evoxbench_directories():
    """Database and model-data directories documented by the upstream README."""

    mo_nas = offline_moo_root() / "off_moo_bench" / "problem" / "mo_nas"
    return mo_nas / "database", mo_nas / "data"


def ensure_offline_moo_on_path():
    suppress_offline_moo_optional_warnings()
    root = str(offline_moo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    # EvoXBench reads these paths back from a per-user file that every importing
    # process rewrites. Exporting them first keeps parallel workers independent
    # of that file; values already set by the user are left alone.
    database, model_data = evoxbench_directories()
    os.environ.setdefault("EVOXBENCH_DATA", str(database))
    os.environ.setdefault("EVOXBENCH_MODEL", str(model_data))
    return root


@contextlib.contextmanager
def _legacy_sklearn_forest_pickles():
    """Let the Molecule oracle's scikit-learn 0.21 forests load under the pinned release.

    Those pickles name modules that later releases made private, store tree
    nodes without the missing-value field, and store leaf class counts where
    current trees store class fractions.
    """

    import sklearn.ensemble._forest as forest_module
    import sklearn.tree._classes as classes_module
    import sklearn.tree._tree as tree_module

    current_tree = tree_module.Tree
    node_dtype = current_tree(1, np.array([2], dtype=np.intp), 1).__getstate__()["nodes"].dtype

    class LegacyTree(current_tree):
        def __setstate__(self, state):
            nodes = state["nodes"]
            if nodes.dtype != node_dtype:
                upgraded = np.zeros(nodes.shape, dtype=node_dtype)
                for field in nodes.dtype.names:
                    upgraded[field] = nodes[field]
                values = np.asarray(state["values"], dtype=np.float64)
                totals = values.sum(axis=-1, keepdims=True)
                state = {
                    **state,
                    "nodes": upgraded,
                    "values": values / np.where(totals == 0.0, 1.0, totals),
                }
            super().__setstate__(state)

    aliases = {
        "sklearn.ensemble.forest": forest_module,
        "sklearn.tree.tree": classes_module,
    }
    saved = {name: sys.modules.get(name) for name in aliases}
    sys.modules.update(aliases)
    tree_module.Tree = LegacyTree
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        tree_module.Tree = current_tree
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_molecule_oracle_module():
    """Import the upstream Molecule module, which builds its oracle on import."""

    ensure_offline_moo_on_path()
    name = "off_moo_bench.problem.moo_molecule_funcs.molecule"
    module = sys.modules.get(name)
    if module is not None:
        return module
    try:
        with _legacy_sklearn_forest_pickles():
            module = importlib.import_module(name)
    except AssertionError as error:
        if "CUDA" not in str(error):
            raise
        raise RuntimeError(
            "The upstream Molecule oracle moves its decoder to CUDA; run Molecule "
            "on a machine with an NVIDIA GPU and a CUDA build of PyTorch."
        ) from error
    for function in module.f.prop_funcs:
        forest = getattr(getattr(function, "func", None), "clf", None)
        for estimator in getattr(forest, "estimators_", ()):
            # Current forests read this attribute, which the saved trees predate.
            if not hasattr(estimator, "monotonic_cst"):
                estimator.monotonic_cst = None
    return module


def build_offline_moo_problem(problem_name, **size):
    """Build the upstream problem; ``size`` holds upstream's ``n_dim``/``n_obj``."""

    canonical_name = canonical_offline_moo_problem_name(problem_name)
    if canonical_name is None:
        raise ValueError(f"Unknown offline-moo problem: {problem_name}")
    if size and (
        canonical_name in DISCRETE_BENCHMARK_PROBLEMS or canonical_name == "molecule"
    ):
        raise ValueError(f"{problem_name} has a fixed size.")
    if canonical_name in DISCRETE_BENCHMARK_PROBLEMS:
        from src.discrete_benchmark import build_discrete_problem

        return build_discrete_problem(canonical_name)
    if canonical_name == "molecule":
        return configure_offline_moo_search_bounds(load_molecule_oracle_module().Molecule())
    ensure_offline_moo_on_path()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Failed to config .* module.*",
                category=UserWarning,
            )
            # Some optional offline-moo dependencies write advisory text to stderr at import time.
            with contextlib.redirect_stderr(io.StringIO()):
                from off_moo_bench.problem import get_problem
    except ImportError as err:
        raise ImportError(
            "Could not import offline-moo problem code. Install the dependencies used "
            "by lamda-bbo/offline-moo, especially numpy, pandas, torch, and pymoo."
        ) from err
    return configure_offline_moo_search_bounds(get_problem(canonical_name, **size))


def configure_offline_moo_search_bounds(problem):
    """Keep RE22 proposals away from its undefined x2=0 boundary."""

    if str(getattr(problem, "name", "")).lower() == "re22":
        problem.xl = np.asarray(problem.xl, dtype=float).copy()
        problem.xl[1] = max(problem.xl[1], 1e-6)
        problem.lbound = problem.lbound.clone()
        problem.lbound[1] = problem.xl[1]
    return problem


def is_offline_moo_problem_object(problem):
    module_name = getattr(problem.__class__, "__module__", "")
    return module_name.startswith("off_moo_bench.")


def is_offline_moo_portfolio(problem):
    if not is_offline_moo_problem_object(problem):
        return False
    return getattr(problem, "name", "").lower() == "moportfolio"


def get_offline_moo_repair(problem):
    if not is_offline_moo_portfolio(problem):
        return None
    ensure_offline_moo_on_path()
    from off_moo_bench.problem.comb_opt.mo_portfolio import PortfolioRepair

    return PortfolioRepair()


def repair_offline_moo_decisions(problem, X, portfolio=True):
    """Clip RE22 to its bounds and repair the designs of MO-Portfolio.

    ``portfolio=False`` leaves the designs of MO-Portfolio as they are.
    """

    if str(getattr(problem, "name", "")).lower() == "re22":
        return np.clip(X, problem.xl, problem.xu)
    repair = get_offline_moo_repair(problem) if portfolio else None
    if repair is None:
        return X
    X = np.asarray(X, dtype=float).copy()
    # The official repair divides by each row sum after thresholding values
    # below 1e-3.  A degenerate all-zero offspring would otherwise produce
    # NaNs; use the neutral uniform portfolio for that pathological row.
    X[~np.isfinite(X)] = 0.0
    X[X < 1e-3] = 0.0
    zero_rows = np.sum(X, axis=1) <= 0.0
    if np.any(zero_rows):
        X[zero_rows] = 1.0 / X.shape[1]
    repaired = np.asarray(repair._do(problem, X), dtype=float)
    if not np.all(np.isfinite(repaired)):
        raise ValueError("Portfolio repair produced non-finite decisions.")
    return repaired


def evaluate_offline_moo_objectives_and_feasibility(problem, X):
    """Evaluate true objectives and expose Molecule's custom feasibility flag.

    Off-MOO-Bench's Molecule task writes ``out["feasible"]`` without declaring
    a Pymoo constraint, so ``Problem.evaluate(..., ["F"])`` silently discards
    that information.  Other tasks retain their normal evaluation path.
    """

    X = np.asarray(X, dtype=float)
    is_molecule = (
        is_offline_moo_problem_object(problem)
        and getattr(problem, "name", "").strip().lower() == "molecule"
    )
    if not is_molecule:
        objectives = problem.evaluate(X, return_values_of=["F"])
        return np.asarray(objectives, dtype=float), None

    out = {}
    problem._evaluate(X, out, mode="eval")
    objectives = np.asarray(out["F"], dtype=float)
    feasible = np.asarray(out["feasible"]).reshape(-1).astype(bool)
    if len(feasible) != len(X):
        raise ValueError(
            "Molecule feasibility output length does not match candidate count."
        )
    return objectives, feasible
