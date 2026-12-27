"""Off-MOO-Bench discrete oracles and NSGA-II operators for pymoo 0.6."""

import contextlib
import importlib.util
import inspect
import os
import pickle
import random
import sys
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from pymoo.core.mutation import Mutation
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.operators.crossover.ox import OrderCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.inversion import InversionMutation
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair

from src.offline_moo_adapter import (
    ensure_offline_moo_on_path,
    evoxbench_directories,
    offline_moo_root,
)
from src.problem_specs import get_problem_spec


_TSP_SIZES = (20, 50, 100)
_KP_SIZES = (50, 100)
_CVRP_SIZES = (20, 50, 100)
_C10_NUMBERS = (1, 2, 3, 8, 9)
_IN1K_NUMBERS = tuple(range(1, 9))
NASBENCH201_TEST = "nasbench201test"

# Registered Off-MOO-Bench task IDs.
DISCRETE_TASK_IDS = {
    **{f"bitsp{size}": f"BiTSP{size}-Exact-v0" for size in _TSP_SIZES},
    **{f"tritsp{size}": f"TriTSP{size}-Exact-v0" for size in _TSP_SIZES},
    **{f"bikp{size}": f"BiKP{size}-Exact-v0" for size in _KP_SIZES},
    **{f"bicvrp{size}": f"BiCVRP{size}-Exact-v0" for size in _CVRP_SIZES},
    "regex": "Regex-Exact-v0",
    "zinc": "ZINC-Exact-v0",
    "rfp": "RFP-Exact-v0",
    NASBENCH201_TEST: "NASBench201Test-Exact-v0",
    **{f"c10mop{number}": f"C10MOP{number}-Exact-v0" for number in _C10_NUMBERS},
    **{f"in1kmop{number}": f"IN1KMOP{number}-Exact-v0" for number in _IN1K_NUMBERS},
}
# Folder names of the official dataset release.
DATA_FOLDERS = {
    **{f"bitsp{size}": f"bi_tsp_{size}" for size in _TSP_SIZES},
    **{f"tritsp{size}": f"tri_tsp_{size}" for size in _TSP_SIZES},
    **{f"bikp{size}": f"bi_kp_{size}" for size in _KP_SIZES},
    **{f"bicvrp{size}": f"bi_cvrp_{size}" for size in _CVRP_SIZES},
    "regex": "regex",
    "zinc": "zinc",
    "rfp": "rfp",
    NASBENCH201_TEST: "nb201_test",
    **{f"c10mop{number}": f"c10mop{number}" for number in _C10_NUMBERS},
    **{f"in1kmop{number}": f"in1kmop{number}" for number in _IN1K_NUMBERS},
}
# Instance files shipped with the upstream permutation problems.
PERMUTATION_ASSETS = {
    **{f"bitsp{size}": f"MOTSP_problem_{size}.pt" for size in _TSP_SIZES},
    **{f"tritsp{size}": f"MOTSP3obj_problem_{size}.pt" for size in _TSP_SIZES},
    **{f"bikp{size}": f"MOKP_problem_{size}.pt" for size in _KP_SIZES},
    **{f"bicvrp{size}": f"MOCVRP_problem_{size}.pt" for size in _CVRP_SIZES},
}
# Knapsack permutations are packing orders, so they keep their first item.
KNAPSACK_PROBLEMS = frozenset(f"bikp{size}" for size in _KP_SIZES)
# Oracle pickles read by the upstream LaMBO task classes.
LAMBO_ORACLE_FILES = {
    "regex": "regex_problem.pkl",
    "zinc": "zinc_problem.pkl",
    "rfp": "proxy_rfp_problem.pkl",
}
# Architecture encodings evaluated by EvoXBench.
NAS_PROBLEMS = frozenset(
    name for name in DISCRETE_TASK_IDS
    if name not in PERMUTATION_ASSETS and name not in LAMBO_ORACLE_FILES
)


def check_official_discrete_data(problem_names):
    root = offline_moo_root() / "data"
    missing = []
    for name in problem_names:
        folder = DATA_FOLDERS[name]
        for suffix in ("-x-0.npy", "-y-0.npy", "-test-x-0.npy", "-test-y-0.npy", "_fronts.json"):
            path = root / folder / f"{folder}{suffix}"
            if not path.is_file():
                missing.append(path.relative_to(root).as_posix())
    if missing:
        raise FileNotFoundError(
            f"Missing official Off-MOO-Bench files under {root}: {', '.join(missing)}"
        )


class _LegacyCache:
    """Unused Pareto-front cache saved in the upstream pymoo 0.5 pickle."""


def _unused_pareto_cache(*args, **kwargs):
    raise NotImplementedError("This task uses the official dataset reference front.")


class _LamboNormalizer:
    # The original Normalizer shares a file with the legacy optimizer stack.
    def __call__(self, values):
        lower = self.loc - 4 * self.scale
        upper = self.loc + 4 * self.scale
        return (np.clip(values, lower, upper) - self.loc) / self.scale


class _LamboOracleUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("lambo.optimizers.pymoo", "Normalizer"):
            return _LamboNormalizer
        if (module, name) == ("pymoo.util.cache", "Cache"):
            return _LegacyCache
        if module == "pymoo.core.problem" and name in {"calc_pf", "calc_ps"}:
            return _unused_pareto_cache
        return super().find_class(module, name)


def _load_lambo_oracle(name):
    root = offline_moo_root() / "off_moo_bench" / "problem" / "lambo"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    path = _lambo_oracle_path(name)
    try:
        with path.open("rb") as handle:
            return _LamboOracleUnpickler(handle).load()
    except ImportError as error:
        raise ImportError(
            f"Cannot load the official {name} oracle. Install the sequence dependencies "
            "listed in experiments/discrete_benchmark/requirements.txt."
        ) from error


class DiscreteBenchmarkProblem(Problem):
    """Bridge integer decisions to the unchanged upstream oracle."""

    # Set by ``oracle_judges_bounds`` for the length of one evaluation.
    oracle_judges_bounds = False

    def __init__(self, name, oracle):
        spec = get_problem_spec(name)
        if (oracle.n_var, oracle.n_obj) != (spec.n_var, spec.n_obj):
            raise ValueError(f"Unexpected dimensions for the official {name} oracle.")
        xl, xu = oracle.xl, oracle.xu
        if name in NAS_PROBLEMS:
            # NASBench201Test keeps the unit bounds of the upstream base class.
            # The EvoXBench search space holds the bounds the other tasks use.
            space = oracle.benchmark.search_space
            xl, xu = np.asarray(space.lb, dtype=float), np.asarray(space.ub, dtype=float)
        super().__init__(n_var=spec.n_var, n_obj=spec.n_obj, xl=xl, xu=xu, vtype=int)
        self.name = name
        self.oracle = oracle
        if name in LAMBO_ORACLE_FILES:
            self.position_limit = np.array([
                len(oracle.tokenizer.encode(candidate.mutant_residue_seq)) - 3
                for candidate in oracle.candidate_pool
            ])

    def _evaluate(self, x, out, *args, **kwargs):
        x = integer_decisions(x)
        if (np.any(x < self.xl) or np.any(x > self.xu)) and not (
            self.oracle_judges_bounds and self.name in NAS_PROBLEMS
        ):
            raise ValueError(f"Out-of-bounds decisions for {self.name}.")
        if self.name in PERMUTATION_ASSETS:
            if not np.all(np.sort(x, axis=1) == np.arange(self.n_var)):
                raise ValueError(f"Non-permutation decisions for {self.name}.")
        if self.name in KNAPSACK_PROBLEMS:
            # The upstream oracle expands its instance tensor in place to the batch size.
            instance = self.oracle.problems
            try:
                self.oracle._evaluate(x, out, *args, **kwargs)
            finally:
                self.oracle.problems = instance
        elif self.name in NAS_PROBLEMS:
            out["F"] = self._evaluate_architectures(x)
        else:
            self.oracle._evaluate(x, out, *args, **kwargs)

    def _evaluate_architectures(self, x):
        # EvoXBench draws from the global numpy and ``random`` generators while
        # it evaluates: the training trial behind a NAS-Bench-201 error, and the
        # unused genes of skipped ResNet50 and MobileNetV3 layers. Seeding those
        # draws from the architecture gives every candidate one reproducible
        # objective vector.
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            rows = []
            for row in np.ascontiguousarray(x, dtype=np.int64):
                seed = zlib.crc32(row.tobytes())
                np.random.seed(seed)
                random.seed(seed)
                if self.name == NASBENCH201_TEST:
                    # This upstream class overrides ``evaluate`` and has no ``_evaluate``.
                    rows.append(self.oracle.evaluate(row[None]))
                else:
                    result = {}
                    self.oracle._evaluate(row[None], result)
                    rows.append(result["F"])
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        return np.vstack(rows).astype(float)

    def get_pareto_front(self):
        if self.name in PERMUTATION_ASSETS:
            return self.oracle.get_pareto_front()
        return None

    def get_nadir_point(self):
        """Nadir point the upstream task reports for its HV reference."""
        if self.name in LAMBO_ORACLE_FILES:
            # ``self.oracle`` is the LaMBO task inside the upstream wrapper class,
            # whose ``get_nadir_point`` returns the constant kept in the registry.
            return np.asarray(get_problem_spec(self.name).nadir_point, dtype=float)
        return np.asarray(self.oracle.get_nadir_point(), dtype=float).reshape(-1)


def _lambo_oracle_path(name):
    root = offline_moo_root() / "off_moo_bench" / "problem" / "lambo"
    return root / "data" / "experiments" / "test" / LAMBO_ORACLE_FILES[name]


def check_discrete_oracle_assets(problem_names):
    """Fail before a run when an upstream oracle cannot be built."""

    ensure_offline_moo_on_path()
    problems = []
    for name in problem_names:
        if name in PERMUTATION_ASSETS:
            asset = offline_moo_root() / "off_moo_bench" / "problem" / "comb_opt" / PERMUTATION_ASSETS[name]
            if not asset.is_file():
                problems.append(f"{name}: missing official instance {asset}")
        elif name in LAMBO_ORACLE_FILES:
            path = _lambo_oracle_path(name)
            if not path.is_file():
                hint = (
                    " (upstream does not ship it; install FoldX and generate it as "
                    "described in external/offline-moo/README.md)"
                    if name == "rfp"
                    else ""
                )
                problems.append(f"{name}: missing official oracle {path}{hint}")
        else:
            if importlib.util.find_spec("evoxbench") is None:
                problems.append(
                    f"{name}: EvoXBench is not installed; see "
                    "experiments/discrete_benchmark/requirements.txt"
                )
            database, model_data = evoxbench_directories()
            database = Path(os.environ.get("EVOXBENCH_DATA", database))
            model_data = Path(os.environ.get("EVOXBENCH_MODEL", model_data))
            for path in (database / "db.sqlite3", model_data):
                if not path.exists():
                    problems.append(
                        f"{name}: missing EvoXBench asset {path}; download the database "
                        "and data archives linked in external/offline-moo/README.md"
                    )
    if problems:
        raise FileNotFoundError("; ".join(dict.fromkeys(problems)))


def build_discrete_problem(name):
    check_discrete_oracle_assets((name,))
    if name in LAMBO_ORACLE_FILES:
        return DiscreteBenchmarkProblem(name, _load_lambo_oracle(name))
    from off_moo_bench.registration import spec
    from off_moo_bench.task import import_name

    task_spec = spec(DISCRETE_TASK_IDS[name])
    oracle = import_name(task_spec.problem)(**task_spec.problem_kwargs)
    return DiscreteBenchmarkProblem(name, oracle)


def load_discrete_official_task(name):
    check_official_discrete_data((name,))
    ensure_offline_moo_on_path()
    from off_moo_bench.registration import spec
    from off_moo_bench.task import Task

    task = spec(DISCRETE_TASK_IDS[name])
    dataset = _nasbench201_test_dataset if name == NASBENCH201_TEST else task.dataset
    return Task(dataset, lambda: build_discrete_problem(name), dataset_kwargs=task.dataset_kwargs)


def _nasbench201_test_dataset(**kwargs):
    # Upstream NB201TestDataset.__init__ forwards a ``num_classes`` keyword that
    # no base class accepts, so the registered task cannot be built. Run the same
    # base initializer on the same registered files without that keyword.
    from off_moo_bench.datasets.discrete.nb201_test_dataset import NB201TestDataset
    from off_moo_bench.datasets.discrete_dataset import DiscreteDataset

    dataset = NB201TestDataset.__new__(NB201TestDataset)
    DiscreteDataset.__init__(
        dataset,
        NB201TestDataset.register_x_shards(),
        NB201TestDataset.register_y_shards(),
        NB201TestDataset.register_x_test_shards(),
        NB201TestDataset.register_y_test_shards(),
        NB201TestDataset.register_fronts_shards(),
        is_logits=False,
        **kwargs,
    )
    return dataset


@contextlib.contextmanager
def oracle_judges_bounds(problem):
    """Hand architectures outside the bounds to the upstream oracle.

    Upstream's ``to_integers`` returns the values 0 to k - 1 at every
    position, also where the designs hold the values 1 to k (IN-1K/MOP1 to 3,
    7 and 8).  Upstream evaluates what it decoded.  Measured on 2026-12-27:
    the oracle answers such a design with infinite objectives on IN-1K/MOP1 to
    3, and the experiment scripts drop a row with a non-finite objective; on
    IN-1K/MOP7 and 8 it returns finite objectives.
    """

    if not isinstance(problem, DiscreteBenchmarkProblem):
        yield
        return
    previous = problem.oracle_judges_bounds
    problem.oracle_judges_bounds = True
    try:
        yield
    finally:
        problem.oracle_judges_bounds = previous


def integer_decisions(x):
    x = np.asarray(x)
    if not np.isfinite(x).all() or not np.array_equal(x, np.rint(x)):
        raise ValueError("Discrete benchmark decisions must be finite integers.")
    return x.astype(np.int64, copy=False)


def project_discrete_decisions(problem, x):
    """Decode continuous proposals to permutations, edits or architectures."""

    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != problem.n_var or not np.isfinite(x).all():
        raise ValueError(f"Expected finite decisions of shape (n, {problem.n_var}).")
    if problem.name in PERMUTATION_ASSETS:
        # The rank of each coordinate is its item ID. Preserve integer
        # permutations and break equal scores by their original position.
        x = np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1)
        if problem.name not in KNAPSACK_PROBLEMS:
            from off_moo_bench.problem.comb_opt.mo_tsp import StartFromZeroRepair

            return StartFromZeroRepair()._do(problem, x)
        return x

    x = np.clip(np.rint(x), problem.xl, problem.xu).astype(np.int64)
    if problem.name in LAMBO_ORACLE_FILES:
        x[:, 1] = np.minimum(x[:, 1], problem.position_limit[x[:, 0]])
    return x


def sample_discrete_decisions(problem, count, rng):
    if problem.name in PERMUTATION_ASSETS:
        proposals = rng.random((count, problem.n_var))
    elif problem.name in NAS_PROBLEMS:
        # Upstream IntegerRandomSampling rounds uniform draws inside the bounds.
        proposals = problem.xl + rng.random((count, problem.n_var)) * (problem.xu - problem.xl)
    else:
        proposals = rng.integers(
            problem.xl.astype(int), problem.xu.astype(int) + 1,
            size=(count, problem.n_var),
        )
        limits = np.minimum(problem.position_limit[proposals[:, 0]], problem.xu[1])
        proposals[:, 1] = rng.integers(int(problem.xl[1]), limits.astype(int) + 1)
    return project_discrete_decisions(problem, proposals)


class _LamboLocalMutation(Mutation):
    """Port LaMBO's default uniform-token LocalMutation to pymoo 0.6."""

    def __init__(self, problem):
        super().__init__(prob=1.0)
        self.pm = PM(eta=16)
        oracle = problem.oracle
        # pymoo 0.5 integer PM perturbs inside half-unit-expanded bounds and rounds.
        self.float_problem = Problem(n_var=oracle.n_var, xl=oracle.xl - 0.5, xu=oracle.xu + 0.5)
        self.position_limit = problem.position_limit
        self.n_tokens = len(oracle.tokenizer.sampling_vocab)
        self.n_operations = len(oracle.op_types)

    def _do(self, problem, x, random_state=None, **kwargs):
        x = integer_decisions(x)
        mutated = self.pm._do(self.float_problem, x, random_state=random_state)
        positions = np.clip(np.rint(mutated[:, 1]), problem.xl[1], problem.xu[1]).astype(int)
        base = x[:, 0]
        return np.column_stack((
            base,
            np.minimum(positions, self.position_limit[base]),
            random_state.integers(self.n_tokens, size=len(x)),
            random_state.integers(self.n_operations, size=len(x)),
        ))


@lru_cache(maxsize=None)
def _upstream_nas_operator_settings():
    ensure_offline_moo_on_path()
    from off_moo_bench.problem.mo_nas.mo_nas import get_genetic_operator

    defaults = inspect.signature(get_genetic_operator).parameters
    return {
        key: float(defaults[key].default)
        for key in ("crx_prob", "crx_eta", "mut_prob", "mut_eta")
    }


def discrete_nsga2_operators(problem):
    if problem.name in PERMUTATION_ASSETS:
        kwargs = {"crossover": OrderCrossover(), "mutation": InversionMutation()}
        if problem.name not in KNAPSACK_PROBLEMS:
            from off_moo_bench.problem.comb_opt.mo_tsp import StartFromZeroRepair

            kwargs["repair"] = StartFromZeroRepair()
        return kwargs

    if problem.name in NAS_PROBLEMS:
        # Upstream get_genetic_operator was written for pymoo 0.5: SBX takes the
        # mating probability and exchanges half of the variables, PM takes the
        # per-variable probability, and one rounding repair follows both.
        settings = _upstream_nas_operator_settings()
        return {
            "crossover": SBX(prob=settings["crx_prob"], prob_var=0.5, eta=settings["crx_eta"]),
            "mutation": PM(prob=1.0, prob_var=settings["mut_prob"], eta=settings["mut_eta"]),
            "repair": RoundingRepair(),
        }

    # Settings in the upstream LaMBO NSGA-II config for sequence tasks.
    return {
        "crossover": SBX(prob=0.0, eta=16, vtype=float, repair=RoundingRepair()),
        "mutation": _LamboLocalMutation(problem),
    }


class DiscreteVariation:
    """Reuse the pymoo operators in optimizers with array-based mating."""

    def __init__(self, problem, rng):
        self.problem = problem
        self.rng = rng
        operators = discrete_nsga2_operators(problem)
        self.crossover = operators["crossover"]
        self.mutation = operators["mutation"]
        self.repair = operators.get("repair")

    def cross(self, individuals, parent_indices):
        parents = Population.new("X", integer_decisions(individuals))
        return self.crossover.do(
            self.problem, parents, parents=parent_indices, random_state=self.rng,
        ).get("X")

    def mutate(self, individuals):
        # Architecture offspring stay real-valued until the rounding repair.
        if self.problem.name not in NAS_PROBLEMS:
            individuals = integer_decisions(individuals)
        offspring = Population.new("X", np.asarray(individuals))
        offspring = self.mutation.do(self.problem, offspring, random_state=self.rng)
        if self.repair is not None:
            offspring = self.repair.do(self.problem, offspring)
        return offspring.get("X")
