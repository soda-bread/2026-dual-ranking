"""Runners of the four uncertainty-aware baselines on official-pool data."""

from __future__ import annotations

import importlib.util
import math
import os
import random
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evolution import polynomial_mutation  # noqa: E402
from src.metrics import candidate_metric_context as _metric_context  # noqa: E402
from src.metrics import HV_PERCENTILES, error_or_nan, evaluate_final_candidates, mse_or_nan  # noqa: E402
from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS  # noqa: E402


BASELINE_ROOT = REPO_ROOT / "experiments" / "baseline"
PROB_VENDOR_ROOT = BASELINE_ROOT / "Prob-RVEA and Prob-MOEA-D 2022"
TGPR_VENDOR_ROOT = BASELINE_ROOT / "TGPR-MO 2023"
PROJECT_MPL_CACHE = REPO_ROOT / ".venv" / "cache" / "matplotlib"
if (REPO_ROOT / ".venv").is_dir():
    PROJECT_MPL_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_MPL_CACHE))

POPULATION_SIZE = 100
DDMOEA_GAN_N_GEN = 100
_REFERENCE_DIRECTION_CACHE = {}


def _desdeo_termination_kwargs(n_gen):
    """Match pymoo's generation count: the initial population is generation 1."""

    n_gen = int(n_gen)
    if n_gen < 1:
        raise ValueError("n_gen must be positive.")
    return {
        "n_iterations": 1,
        "n_gen_per_iter": n_gen - 1,
        "total_function_evaluations": 0,
    }


# Drivers of Prob-RVEA and Prob-MOEA/D (``gen_per_iter_set`` in Main_Execute.py):
# the reference vectors are adapted before every tenth generation.
OFFICIAL_ADAPTATION_INTERVAL = 10
# Simplex-lattice divisions of the official BaseDecompositionEA, from two
# objectives on; more than ten objectives use the last value.
OFFICIAL_LATTICE_RESOLUTIONS = (49, 13, 7, 5, 4, 3, 3, 3, 3)


def _official_reference_vector_count(n_objectives):
    """Reference vectors of the official code: 50 for two objectives, 105 for three."""

    n_objectives = int(n_objectives)
    if n_objectives < 2:
        raise ValueError("Reference vectors need at least two objectives.")
    index = min(n_objectives - 2, len(OFFICIAL_LATTICE_RESOLUTIONS) - 1)
    resolution = OFFICIAL_LATTICE_RESOLUTIONS[index]
    return math.comb(resolution + n_objectives - 1, n_objectives - 1)


def _prob_rvea_offspring_count(benchmark_problem, live_population_size):
    """Offspring that one Prob-RVEA generation evaluates.

    The official SBX mates pairs and completes an odd population with its
    first parent, so 105 parents give 106 children.  The operators of the
    discrete problems return one child per parent.
    """

    count = int(live_population_size)
    if getattr(benchmark_problem, "name", None) in DISCRETE_BENCHMARK_PROBLEMS:
        return count
    return count + count % 2


def _generations_within_budget(
    n_gen, pop_size, live_population_size, offspring_count=None
):
    """Last generation that spent at most ``n_gen * pop_size`` evaluations.

    The live population of Prob-RVEA and Prob-MOEA/D has one design per
    reference vector, not ``pop_size``.  Generation 1 is the initial
    population.
    """

    live = int(live_population_size)
    offspring = live if offspring_count is None else int(offspring_count)
    budget = int(n_gen) * int(pop_size)
    return 1 + max(0, (budget - live) // offspring)


def _official_generation_count(
    n_gen, pop_size, live_population_size, offspring_count=None
):
    """Generations under the stopping rule of the official code.

    ``BaseEA.check_FE_count`` starts another generation while the evaluations
    so far are at most the budget, so a run ends just above ``n_gen * pop_size``.
    """

    live = int(live_population_size)
    if live > int(n_gen) * int(pop_size):
        return 1
    return 1 + _generations_within_budget(
        n_gen, pop_size, live, offspring_count
    )


def _history_generation_map(
    generations, n_gen, pop_size, live_population_size, offspring_count=None
):
    """Own generation to record for every generation of the shared history.

    The own generation is the last one that spent no more evaluations than the
    other methods spent by the shared generation.  Generation 1 stays the
    initial population and ``n_gen`` the final one.
    """

    last = _official_generation_count(
        n_gen, pop_size, live_population_size, offspring_count
    )
    mapping = {}
    for generation in generations or ():
        generation = int(generation)
        if generation == int(n_gen):
            own = last
        elif generation == 1:
            own = 1
        else:
            own = min(
                last,
                _generations_within_budget(
                    generation, pop_size, live_population_size, offspring_count
                ),
            )
        mapping[generation] = own
    return mapping


def _run_with_official_adaptation(evolver, offspring_generations):
    """Iterations of ten generations, as in the official drivers.

    ``iterate`` adapts the reference vectors to the objective ranges of the
    live population before it runs its generations.  The last iteration is
    shortened when the budget leaves fewer than ten.
    """

    remaining = int(offspring_generations)
    while remaining > 0:
        evolver.n_gen_per_iter = min(OFFICIAL_ADAPTATION_INTERVAL, remaining)
        evolver.iterate()
        remaining -= evolver.n_gen_per_iter


def _require_official_reference_vectors(evolver, expected_count):
    """The evolver holds the simplex lattice that the population was sized for."""

    count = int(evolver.reference_vectors.number_of_vectors)
    if count != int(expected_count):
        raise RuntimeError(
            f"Expected {expected_count} reference vectors; the evolver has {count}."
        )


def _desdeo_run_counters(evolver):
    """Report the initial generation plus completed offspring generations."""

    return {
        "optimizer_generation_count": 1
        + int(getattr(evolver, "_current_gen_count", 0)),
        "surrogate_evaluation_count": int(
            getattr(evolver, "_function_evaluation_count", 0)
        ),
    }


def _crowding_distance(objectives):
    """Deterministic NSGA-II crowding distance for one Pareto front."""

    objectives = np.asarray(objectives, dtype=float)
    n_points = len(objectives)
    if n_points <= 2:
        return np.full(n_points, np.inf)
    distance = np.zeros(n_points, dtype=float)
    for objective_index in range(objectives.shape[1]):
        order = np.argsort(objectives[:, objective_index], kind="mergesort")
        distance[order[[0, -1]]] = np.inf
        span = (
            objectives[order[-1], objective_index]
            - objectives[order[0], objective_index]
        )
        if not np.isfinite(span) or span <= 0.0:
            continue
        distance[order[1:-1]] += (
            objectives[order[2:], objective_index]
            - objectives[order[:-2], objective_index]
        ) / span
    return distance


def _rank_and_crowding_indices(objectives, target_size):
    """Select a fixed number by Pareto rank, then deterministic crowding."""

    objectives = np.asarray(objectives, dtype=float)
    target_size = int(target_size)
    if target_size < 1 or target_size > len(objectives):
        raise ValueError("target_size must be within the candidate count.")
    selected = []
    for front in NonDominatedSorting().do(objectives):
        front = np.asarray(front, dtype=int)
        remaining = target_size - len(selected)
        if len(front) <= remaining:
            selected.extend(front.tolist())
        else:
            crowding = _crowding_distance(objectives[front])
            order = np.lexsort((front, -crowding))
            selected.extend(front[order[:remaining]].tolist())
            break
        if len(selected) == target_size:
            break
    return np.asarray(selected, dtype=int)


def _selection_safe_objectives(objectives):
    """Make deterministic fallback selection robust to invalid predictions."""

    objectives = np.asarray(objectives, dtype=float)
    if objectives.ndim != 2:
        raise ValueError("Selection objectives must be a two-dimensional array.")
    finite_rows = np.all(np.isfinite(objectives), axis=1)
    if np.all(finite_rows):
        return objectives
    finite_values = objectives[finite_rows]
    replacement = (
        np.max(finite_values, axis=0) + 1.0
        if len(finite_values)
        else np.ones(objectives.shape[1], dtype=float)
    )
    safe = objectives.copy()
    safe[~finite_rows] = replacement
    return safe


def _install_exact_reference_vectors(evolver, n_objectives, population_size):
    """Install exactly one deterministic reference vector per live individual."""

    population_size = int(population_size)
    cache_key = (int(n_objectives), population_size)
    if cache_key not in _REFERENCE_DIRECTION_CACHE:
        _REFERENCE_DIRECTION_CACHE[cache_key] = np.asarray(
            get_reference_directions(
                "energy",
                cache_key[0],
                population_size,
                seed=1,
            ),
            dtype=float,
        )
    directions = _REFERENCE_DIRECTION_CACHE[cache_key].copy()
    if directions.shape != (population_size, int(n_objectives)):
        raise ValueError(
            f"Expected {population_size} reference vectors with "
            f"{n_objectives} objectives; got {directions.shape}."
        )

    vectors = evolver.reference_vectors
    vectors.values = directions.copy()
    vectors.values_planar = directions.copy()
    vectors.normalize()
    vectors.initial_values = vectors.values.copy()
    vectors.initial_values_planar = vectors.values_planar.copy()
    vectors.neighbouring_angles()


def _install_degenerate_range_guard(evolver):
    """Skip an adaptation of Prob-MOEA/D when an objective has no range.

    The official adaptation multiplies the reference vectors by the objective
    ranges of the live population.  A constant objective (RE24 can have one in
    its initial population) turns an endpoint direction into a zero vector and
    makes the PBI selection fail.  The vectors then keep their values until
    the next adaptation; every other adaptation is the official one.
    """

    vectors = evolver.reference_vectors
    official_adapt = vectors.adapt

    def adapt(self, fitness):
        ranges = np.ptp(np.asarray(fitness, dtype=float), axis=0)
        if np.any(~np.isfinite(ranges) | (ranges <= np.finfo(float).eps)):
            print(
                "Prob-MOEA/D: keeping the reference vectors because an "
                f"objective range is degenerate: {ranges.tolist()}"
            )
            return
        official_adapt(fitness)

    vectors.adapt = types.MethodType(adapt, vectors)


def _install_population_size_preserving_selection(evolver, population_size):
    """Preserve APD selections and deterministically fill empty vectors."""

    operator = evolver.selection_operator
    if getattr(operator, "_experiment_fixed_population_selection", False):
        return
    target_size = int(population_size)
    original_do = operator.do

    def fixed_do(self, pop, vectors):
        raw = np.asarray(original_do(pop, vectors), dtype=int).reshape(-1)
        selected = []
        seen = set()
        for index in raw:
            index = int(index)
            if 0 <= index < len(pop.individuals) and index not in seen:
                seen.add(index)
                selected.append(index)

        objectives = _selection_safe_objectives(pop.fitness)
        if len(selected) > target_size:
            local = _rank_and_crowding_indices(
                objectives[np.asarray(selected, dtype=int)],
                target_size,
            )
            selected = np.asarray(selected, dtype=int)[local].tolist()
        elif len(selected) < target_size:
            remaining = np.asarray(
                [i for i in range(len(objectives)) if i not in seen],
                dtype=int,
            )
            needed = target_size - len(selected)
            if len(remaining) < needed:
                raise ValueError(
                    f"APD population has only {len(selected) + len(remaining)} "
                    f"candidates; {target_size} are required."
                )
            local = _rank_and_crowding_indices(objectives[remaining], needed)
            selected.extend(remaining[local].tolist())
        return np.asarray(selected, dtype=int)

    operator.do = types.MethodType(fixed_do, operator)
    operator._experiment_fixed_population_selection = True


def _install_complete_generation_time_penalty(
    evolver,
    *,
    restore_rvea_objective_factor=False,
):
    """Evaluate APD at generations 1..T instead of 0..T-1.

    DESDEO invokes selection before incrementing ``_current_gen_count``.  The
    official-pool protocol therefore needs the upcoming generation in the
    RVEA time ratio.  Some TGPR vendor code also clips the *whole* ``M*t^alpha``
    factor to one; only ``t`` should be clipped according to the RVEA formula.
    """

    total_generations = int(getattr(evolver, "total_gen_count", 0))
    if total_generations <= 0:
        return

    def generation_time():
        return float(
            np.clip(
                (int(getattr(evolver, "_current_gen_count", 0)) + 1)
                / total_generations,
                0.0,
                1.0,
            )
        )

    evolver.time_penalty_function = generation_time
    operator = evolver.selection_operator
    operator.time_penalty_function = generation_time

    if restore_rvea_objective_factor:
        def partial_penalty_factor(self):
            time_ratio = float(np.clip(self.time_penalty_function(), 0.0, 1.0))
            return (time_ratio ** self.alpha) * self.n_of_objectives

        operator._partial_penalty_factor = types.MethodType(
            partial_penalty_factor,
            operator,
        )


def _repair_values_for_problem(benchmark_problem, values):
    """Apply finite box repair plus any official problem-specific repair."""

    from src.offline_moo_adapter import repair_offline_moo_decisions

    values = np.asarray(values, dtype=float)
    was_one_dimensional = values.ndim == 1
    values_2d = values.reshape(1, -1) if was_one_dimensional else values.copy()
    values_2d = _repair_decision_vectors(
        values_2d,
        benchmark_problem.xl,
        benchmark_problem.xu,
    )
    values_2d = np.asarray(
        repair_offline_moo_decisions(benchmark_problem, values_2d),
        dtype=float,
    )
    return values_2d[0] if was_one_dimensional else values_2d


def _install_problem_decision_repair(
    population,
    benchmark_problem,
    *,
    repair_population_add,
):
    """Attach the same official-domain repair used by the Pymoo methods."""

    def repair(self, individual):
        return _repair_values_for_problem(benchmark_problem, individual)

    population.repair = types.MethodType(repair, population)
    if repair_population_add:
        original_add = population.add

        def add(self, offsprings, use_surrogates=False):
            repaired = _repair_values_for_problem(benchmark_problem, offsprings)
            return original_add(repaired, use_surrogates)

        population.add = types.MethodType(add, population)


def _install_discrete_desdeo_variation(population, problem, seed, *, neighborhood=False):
    if getattr(problem, "name", None) not in DISCRETE_BENCHMARK_PROBLEMS:
        return
    from src.discrete_benchmark import DiscreteVariation

    rng = np.random.default_rng(seed)
    variation = DiscreteVariation(problem, rng)

    def cross(individuals, parent_indices=None):
        if parent_indices is None:
            parent_indices = rng.permutation(len(individuals))
        count = len(parent_indices)
        pairs = np.resize(parent_indices, count + count % 2).reshape(-1, 2)
        return variation.cross(individuals, pairs)[:count]

    if neighborhood:
        population.recombination = types.SimpleNamespace(do=cross)
        population.mutation = types.SimpleNamespace(do=variation.mutate)
    else:
        def recombine(individuals, parent_indices=None):
            return variation.mutate(cross(individuals, parent_indices))

        population.recombination = types.SimpleNamespace(do=recombine)


def _validate_official_desdeo_budget(
    evolver, n_gen, population_size, offspring_count=None
):
    """Fail loudly if a baseline silently violates the shared protocol."""

    counters = _desdeo_run_counters(evolver)
    expected_generations = int(n_gen)
    if offspring_count is None:
        offspring_count = population_size
    expected_evaluations = int(population_size) + (
        expected_generations - 1
    ) * int(offspring_count)
    live_count = int(len(evolver.population.individuals))
    if counters["optimizer_generation_count"] != expected_generations:
        raise RuntimeError(
            f"Expected {expected_generations} generations; got "
            f"{counters['optimizer_generation_count']}."
        )
    if counters["surrogate_evaluation_count"] != expected_evaluations:
        raise RuntimeError(
            f"Expected {expected_evaluations} surrogate evaluations; got "
            f"{counters['surrogate_evaluation_count']}."
        )
    if live_count != int(population_size):
        raise RuntimeError(
            f"Expected final live population {population_size}; got {live_count}."
        )
    return counters


def _fixed_desdeo_output(evolver, surrogate_problem, target_size):
    """Return the strict final live population used by official-pool runs."""

    target_size = int(target_size)
    solution = np.asarray(evolver.population.individuals, dtype=float)
    if solution.ndim == 1:
        solution = solution.reshape(1, -1)
    if len(solution) != target_size:
        raise ValueError(
            f"Expected {target_size} final DESDEO candidates; got {len(solution)}."
        )
    objectives = _predict_desdeo_surrogate(surrogate_problem, solution)
    return solution, objectives

def set_optimization_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        import pyro
        pyro.set_rng_seed(seed)
    except ImportError:
        pass
def install_pydoe2_imp_compatibility():
    """Allow the last pyDOE2 release to import on Python 3.12 and newer."""
    if "imp" not in sys.modules and importlib.util.find_spec("imp") is None:
        sys.modules["imp"] = types.ModuleType("imp")


install_pydoe2_imp_compatibility()


def _activate_vendor(vendor_root):
    vendor_root = str(Path(vendor_root).resolve())
    for existing_root in (str(PROB_VENDOR_ROOT.resolve()), str(TGPR_VENDOR_ROOT.resolve())):
        while existing_root in sys.path:
            sys.path.remove(existing_root)
    sys.path.insert(0, vendor_root)

    prefixes = ("desdeo_emo", "desdeo_problem", "desdeo_tools", "framework")
    for module_name in list(sys.modules):
        if any(
            module_name == prefix or module_name.startswith(prefix + ".")
            for prefix in prefixes
        ):
            del sys.modules[module_name]


def _dataset_hook_not_installed(name):
    raise RuntimeError(
        f"{name} has no data of its own: the experiment runner installs the "
        "offline rows of the official pool before it calls a baseline."
    )


def generate_offline_dataset(problem, config, problem_name=None):
    """Offline training rows.  The experiment runner installs the loader."""

    _dataset_hook_not_installed("generate_offline_dataset")


def generate_offline_test_dataset(problem, config, problem_name=None):
    """Offline test rows.  The experiment runner installs the loader."""

    _dataset_hook_not_installed("generate_offline_test_dataset")


def initial_population_from_offline_dataset(
    x_data,
    population_size=POPULATION_SIZE,
    seed=None,
):
    """Initial population.  The experiment runner installs the official one."""

    _dataset_hook_not_installed("initial_population_from_offline_dataset")


def _repair_decision_vectors(decision_vectors, lower_bounds, upper_bounds):
    decision_vectors = np.asarray(decision_vectors, dtype=float)
    lower_bounds = np.asarray(lower_bounds, dtype=float)
    upper_bounds = np.asarray(upper_bounds, dtype=float)
    midpoint = (lower_bounds + upper_bounds) / 2
    decision_vectors = np.where(np.isfinite(decision_vectors), decision_vectors, midpoint)
    return np.minimum(np.maximum(decision_vectors, lower_bounds), upper_bounds)


def _install_prob_population_numeric_compatibility():
    population_module = importlib.import_module("desdeo_emo.population.Population")
    population_class = population_module.Population
    if getattr(population_class, "_offline_finite_repair_installed", False):
        return

    original_add = population_class.add

    def add(self, offsprings, use_surrogates=False):
        offsprings = _repair_decision_vectors(
            offsprings,
            self.lower_limits,
            self.upper_limits,
        )
        return original_add(self, offsprings, use_surrogates)

    population_class.add = add
    population_class._offline_finite_repair_installed = True


def _install_gpy_numpy_compatibility():
    """Restore the NumPy module alias imported by older GPy releases."""
    sys.modules.setdefault("numpy.linalg.linalg", np.linalg)


def _install_tgpr_numeric_compatibility():
    population_module = importlib.import_module("desdeo_emo.population.Population")
    population_class = population_module.Population
    if not getattr(population_class, "_offline_finite_repair_installed", False):
        original_add = population_class.add

        def add(self, offsprings, use_surrogates=False):
            offsprings = _repair_decision_vectors(
                offsprings,
                self.lower_limits,
                self.upper_limits,
            )
            return original_add(self, offsprings, use_surrogates)

        population_class.add = add
        population_class._offline_finite_repair_installed = True

    surrogate_module = importlib.import_module(
        "desdeo_problem.surrogatemodels.surrogate_treedGP"
    )
    surrogate_class = surrogate_module.treeGP
    if not getattr(surrogate_class, "_offline_finite_repair_installed", False):
        original_predict = surrogate_class.predict

        def predict(self, x):
            # As in the official code, a query is predicted where it lies, also
            # outside the range of the training rows.  Only a non-finite
            # coordinate is replaced.
            x = np.asarray(x, dtype=float)
            training_x = np.asarray(self.X, dtype=float)
            training_midpoint = (
                np.nanmin(training_x, axis=0) + np.nanmax(training_x, axis=0)
            ) / 2
            x = np.where(np.isfinite(x), x, training_midpoint)
            model_x = (
                self._transform_inputs(x)
                if hasattr(self, "_transform_inputs")
                else x
            )
            try:
                y_mean, y_stdev = original_predict(self, x)
            except ValueError:
                y_mean = np.asarray(self.regr.predict(X=model_x), dtype=float)
                y_stdev = None
            y_mean = np.asarray(y_mean, dtype=float)
            non_finite = ~np.isfinite(y_mean)
            if np.any(non_finite):
                tree_prediction = np.asarray(
                    self.regr.predict(X=model_x),
                    dtype=float,
                )
                y_mean = np.where(non_finite, tree_prediction, y_mean)
            return y_mean, y_stdev

        surrogate_class.predict = predict
        surrogate_class._offline_finite_repair_installed = True


def _install_prob_moead_official_selection():
    """Let the official ``ProbMOEAD_select`` run in a batch, statement for statement.

    The official file is used unedited.  Its selection replaces a neighbor
    when more than half of the sample pairs score the neighbor's PBI above the
    offspring's.  Three things around that rule are replaced, none of which
    changes a selection: the density figure that the file draws for every
    offspring, the density fit whose result the rule never reads, and the
    ``n_samples**2`` pair table, whose count a sort gives exactly.  The line
    that the file prints for every offspring is silenced.

    Call this after the Prob vendor tree is active, without activating it
    again: the surrogate problem belongs to the modules imported then.
    """

    selection_module = importlib.import_module("desdeo_emo.selection.ProbMOEAD_select")
    if getattr(selection_module, "_batch_selection_installed", False):
        return
    probability_wrong = importlib.import_module(
        "desdeo_emo.othertools.ProbabilityWrong"
    ).Probability_wrong

    class BatchProbabilityWrong(probability_wrong):
        def compute_pdf(self, samples=None, bw=None):
            return None

        def plt_density(self, samples):
            return None

        def compute_probability_wrong_MC(self, samples_A, samples_B):
            samples_A = np.asarray(samples_A, dtype=float)
            samples_B = np.asarray(samples_B, dtype=float)
            if np.isnan(samples_A).any() or np.isnan(samples_B).any():
                return super().compute_probability_wrong_MC(samples_A, samples_B)
            # Pairs with A > B: for every A, the B values strictly below it.
            pairs = np.searchsorted(np.sort(samples_B), samples_A, side="left").sum()
            return pairs / (self.n_samples ** 2)

    selection_module.Probability_wrong = BatchProbabilityWrong
    selection_module.print = lambda *args, **kwargs: None
    selection_module._batch_selection_installed = True


def _build_tgpr_rvea(
    RVEA,
    surrogate_problem,
    initial_population,
    *,
    population_size,
    total_function_evaluations,
    n_iterations,
    n_gen_per_iter,
):
    population_size = int(population_size)
    init_pop = np.asarray(initial_population, dtype=float)[:population_size].copy()
    return RVEA(
        surrogate_problem,
        use_surrogates=True,
        population_size=population_size,
        population_params={
            "design": "InitSamples",
            "init_pop": init_pop,
        },
        n_iterations=int(n_iterations),
        n_gen_per_iter=int(n_gen_per_iter),
        total_function_evaluations=int(total_function_evaluations),
    )


def _build_kriging_surrogate(
    benchmark_problem,
    x_data,
    y_data,
    *,
    model_seed,
):
    """Train the Kriging surrogates of Prob-RVEA and Prob-MOEA/D.

    The model normalizes inputs and outputs, fits one length scale per
    variable and uses ``alpha=1e-8``.  The Kriging of the official code (one
    length scale, no normalization, ``alpha=0``) is not used: it cannot be
    fitted when the offline rows repeat a design.
    """

    _activate_vendor(PROB_VENDOR_ROOT)
    from desdeo_problem.Problem import DataProblem
    from desdeo_problem.surrogatemodels.SurrogateKriging import SurrogateKriging

    n_var = benchmark_problem.n_var
    n_obj = benchmark_problem.n_obj
    x_names = [f"x{i}" for i in range(1, n_var + 1)]
    y_names = [f"f{i}" for i in range(1, n_obj + 1)]
    bounds = pd.DataFrame(
        np.vstack((benchmark_problem.xl, benchmark_problem.xu)),
        columns=x_names,
        index=["lower_bound", "upper_bound"],
    )
    data = pd.DataFrame(np.hstack((x_data, y_data)), columns=x_names + y_names)
    surrogate_problem = DataProblem(
        data=data,
        variable_names=x_names,
        objective_names=y_names,
        bounds=bounds,
    )
    surrogate_problem.train(
        SurrogateKriging,
        model_parameters={
            "normalize_inputs": True,
            "normalize_y": True,
            "alpha": 1e-8,
            "random_state": int(model_seed),
        },
    )
    return surrogate_problem


def _evaluate_solution(
    benchmark_problem,
    solution,
    obj,
    hv,
    obj_min,
    obj_max,
    final_output_size=None,
):
    submitted_solution_count = 0

    def zero_result(reason, non_finite_candidate_count=0):
        print(f"No feasible final solution for metric evaluation: {reason}. Metrics set to NaN.")
        return {
            "solution_count": 0,
            "submitted_solution_count": int(submitted_solution_count),
            "final_output_target": final_output_size,
            "mse_sur_real": np.nan,
            "sur_real_mse": np.nan,
            "hv_real": np.nan,
            "non_finite_candidate_count": int(non_finite_candidate_count),
            "no_feasible_solution": True,
            "no_feasible_reason": str(reason),
        }

    if solution is None or obj is None:
        return zero_result("missing final X or F")

    solution = np.asarray(solution, dtype=float)
    obj = np.asarray(obj, dtype=float)
    if solution.size == 0 or obj.size == 0:
        return zero_result("empty final X or F")
    if solution.ndim == 1:
        solution = solution.reshape(1, -1)
    if obj.ndim == 1:
        obj = obj.reshape(1, -1)
    submitted_solution_count = int(len(solution))
    if len(obj) != submitted_solution_count:
        return zero_result("final X and F row counts do not match")
    if (
        final_output_size is not None
        and submitted_solution_count != int(final_output_size)
    ):
        return zero_result(
            f"expected {int(final_output_size)} final candidates, got "
            f"{submitted_solution_count}"
        )

    try:
        evaluation = evaluate_final_candidates(
            benchmark_problem, solution, (hv, obj_min, obj_max),
            surrogate_y=obj,
        )
    except Exception as err:
        return zero_result(f"candidate evaluation failed: {type(err).__name__}: {err}")
    count = len(evaluation["candidates"])
    non_finite_candidate_count = submitted_solution_count - count
    if not count:
        return zero_result(
            "all optimized candidates are non-finite or infeasible",
            non_finite_candidate_count,
        )
    mse = evaluation["MSEsur_real"]
    result = {
        "solution_count": count,
        "submitted_solution_count": submitted_solution_count,
        "final_output_target": final_output_size,
        "mse_sur_real": mse,
        "sur_real_mse": mse,
        "hv_real": evaluation["HVreal"],
        "hv_percentiles": {name: evaluation[name] for name in HV_PERCENTILES},
        "non_finite_candidate_count": non_finite_candidate_count,
        # Saved by the runner as the candidate archive of the run.
        "candidate_arrays": {
            "X": evaluation["candidates"],
            "F_real": evaluation["real_y"],
            "F_surrogate": evaluation["surrogate_y"],
        },
    }
    return result


def _history_values(result):
    """Metrics of one scored population that are recorded per generation."""

    if result.get("no_feasible_solution"):
        raise ValueError(result.get("no_feasible_reason") or "no finite feasible solution")
    return {
        "MSEsur_real": result["mse_sur_real"],
        "HVreal": result["hv_real"],
        **result["hv_percentiles"],
        "solution_count": int(result["solution_count"]),
    }


def _record_desdeo_generations(evolver, generations):
    """Copy the live population of the generations that are scored later.

    Generation 1 is the initial population, and every ``_next_gen`` call of a
    DESDEO evolver completes one more.  Only copies are taken, so the search
    is unchanged.  Call this after the evolver is fully set up.
    """

    generations = frozenset(int(generation) for generation in generations or ())
    snapshots = {}
    if not generations:
        return snapshots

    def copy_population():
        generation = 1 + int(getattr(evolver, "_current_gen_count", 0))
        if generation in generations:
            snapshots[generation] = {
                "X": np.array(evolver.population.individuals, dtype=float, copy=True),
                "F": np.array(evolver.population.objectives, dtype=float, copy=True),
            }

    next_gen = evolver._next_gen

    def recorded_next_gen():
        outcome = next_gen()
        copy_population()
        return outcome

    evolver._next_gen = recorded_next_gen
    copy_population()
    return snapshots


def _add_generation_history(result, snapshots, score, n_gen):
    """Score the recorded populations, after the search and its timing.

    ``score(snapshot)`` evaluates one recorded population like the final one.
    The population of generation ``n_gen`` is the final one, whose metrics
    ``result`` holds already.  The time spent here is reported separately, so
    that the runner keeps it out of the measured runtimes.
    """

    if not snapshots:
        return
    from src.generation_history import collect_history

    started = time.time()
    known = {}
    if not result.get("no_feasible_solution"):
        known[int(n_gen)] = _history_values(result)
    result["generation_metrics"] = collect_history(
        snapshots, lambda snapshot: _history_values(score(snapshot)), known=known,
    )
    result["history_time"] = time.time() - started


def _predict_desdeo_surrogate(surrogate_problem, x_data):
    evaluation = surrogate_problem.evaluate(x_data, use_surrogate=True)
    return np.asarray(evaluation.objectives, dtype=float)


def _format_result_value(value, digits=3):
    if value is None:
        return "nan"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return "nan"
    if value == 0.0:
        return "0"
    return f"{value:.{int(digits)}e}"


def _compute_offline_test_mse(benchmark_problem, config, predict_fn, problem_name=None):
    x_test, y_test = generate_offline_test_dataset(
        benchmark_problem,
        config,
        problem_name=problem_name,
    )
    # An invalid error (NaN) does not stop the run: see ``error_or_nan``.
    return error_or_nan(
        lambda: mse_or_nan(y_test, np.asarray(predict_fn(x_test), dtype=float)), "MSEpre"
    )


def print_seed_result(result, seed, elapsed, problem_name, method_name):
    print(
        f"Seed {seed} | {problem_name} | {method_name} | "
        f"Time: {_format_result_value(elapsed)}s | "
        f"MSE_test: {_format_result_value(result.get('offline_test_mse', float('nan')))} | "
        f"MSE_sur_real: {_format_result_value(result.get('mse_sur_real', float('nan')))} | "
        f"HV_real: {_format_result_value(result.get('hv_real', float('nan')))}"
    )



def _require_official_pool(config):
    """The baselines run on the offline rows of the official pool only."""

    source = config.get("dataset_source")
    if source != "official_pool":
        raise ValueError(
            f"dataset_source must be 'official_pool'; got {source!r}."
        )


def _run_prob_rvea_problem(problem_name, benchmark_problem, config, seeds, *, metrics=None):
    _require_official_pool(config)
    x_data, y_data = generate_offline_dataset(
        benchmark_problem,
        config,
        problem_name=problem_name,
    )
    n_gen = int(config.get("n_gen", 100))
    pop_size = int(config.get("pop_size", POPULATION_SIZE))
    # One design per official reference vector, as in the official code.
    population_size = _official_reference_vector_count(benchmark_problem.n_obj)
    offspring_count = _prob_rvea_offspring_count(benchmark_problem, population_size)
    own_generations = _official_generation_count(
        n_gen, pop_size, population_size, offspring_count
    )
    termination_kwargs = _desdeo_termination_kwargs(own_generations)
    history_map = _history_generation_map(
        config.get("history_generations"),
        n_gen,
        pop_size,
        population_size,
        offspring_count,
    )
    model_seed = int(config.get("model_seed", config["train_seed"]))
    set_optimization_seed(model_seed)
    surrogate_problem = _build_kriging_surrogate(
        benchmark_problem,
        x_data,
        y_data,
        model_seed=model_seed,
    )
    offline_test_mse = _compute_offline_test_mse(
        benchmark_problem,
        config,
        lambda x_test: _predict_desdeo_surrogate(surrogate_problem, x_test),
        problem_name=problem_name,
    )
    from desdeo_emo.EAs.ProbRVEA import ProbRVEA_v3

    use_truss2d_repair = str(problem_name).lower() == "truss2d"
    if use_truss2d_repair:
        _install_prob_population_numeric_compatibility()
    hv, obj_min, obj_max = metrics or _metric_context(
        problem_name,
        benchmark_problem,
        objective_values=config.get("metric_reference_values", y_data),
    )

    run_results = []
    for seed in seeds:
        seed_started = time.time()
        try:
            set_optimization_seed(seed)
            seed_initial_population = initial_population_from_offline_dataset(
                x_data, population_size=population_size, seed=seed
            )
            start_time = time.time()
            evolver = ProbRVEA_v3(
                surrogate_problem,
                use_surrogates=True,
                population_size=population_size,
                population_params={
                    "design": "InitSamples",
                    "init_pop": seed_initial_population.copy(),
                },
                **termination_kwargs,
            )
            _require_official_reference_vectors(evolver, population_size)
            _install_population_size_preserving_selection(
                evolver,
                population_size,
            )
            _install_complete_generation_time_penalty(evolver)
            _install_problem_decision_repair(
                evolver.population,
                benchmark_problem,
                repair_population_add=True,
            )
            _install_discrete_desdeo_variation(evolver.population, benchmark_problem, seed)
            recorded = _record_desdeo_generations(evolver, history_map.values())
            _run_with_official_adaptation(evolver, own_generations - 1)
            elapsed = time.time() - start_time
            run_counters = _validate_official_desdeo_budget(
                evolver,
                own_generations,
                population_size,
                offspring_count,
            )
            snapshots = {
                generation: recorded[own] for generation, own in history_map.items()
            }
            final_solution, final_obj = _fixed_desdeo_output(
                evolver, surrogate_problem, population_size
            )
            result = _evaluate_solution(
                benchmark_problem,
                final_solution,
                final_obj,
                hv,
                obj_min,
                obj_max,
                final_output_size=population_size,
            )
            _add_generation_history(
                result,
                snapshots,
                # As _fixed_desdeo_output: the surrogate means at the designs.
                lambda snapshot: _evaluate_solution(
                    benchmark_problem,
                    snapshot["X"],
                    _predict_desdeo_surrogate(surrogate_problem, snapshot["X"]),
                    hv, obj_min, obj_max, final_output_size=population_size,
                ),
                n_gen,
            )
            result.update(run_counters)
            result["offline_test_mse"] = float(offline_test_mse)
            result["seed"] = seed
            result["time"] = elapsed
            run_results.append(result)
            print_seed_result(
                result,
                seed=seed,
                elapsed=elapsed,
                problem_name=problem_name,
                method_name="Prob-RVEA",
            )
        except Exception as error:
            elapsed = time.time() - seed_started
            result = {
                "seed": seed,
                "time": elapsed,
                "solution_count": 0,
                "offline_test_mse": float(offline_test_mse),
                "mse_sur_real": np.nan,
                "sur_real_mse": np.nan,
                "hv_real": np.nan,
                "error_message": f"{type(error).__name__}: {error}",
            }
            run_results.append(result)
            print(f"Seed {seed} failed: {type(error).__name__}: {error}")
    return run_results


def _run_prob_moead_problem(problem_name, benchmark_problem, config, seeds, *, metrics=None):
    _require_official_pool(config)
    x_data, y_data = generate_offline_dataset(
        benchmark_problem,
        config,
        problem_name=problem_name,
    )
    n_gen = int(config.get("n_gen", 100))
    pop_size = int(config.get("pop_size", POPULATION_SIZE))
    # One design per official reference vector, as in the official code.
    population_size = _official_reference_vector_count(benchmark_problem.n_obj)
    own_generations = _official_generation_count(n_gen, pop_size, population_size)
    termination_kwargs = _desdeo_termination_kwargs(own_generations)
    history_map = _history_generation_map(
        config.get("history_generations"), n_gen, pop_size, population_size
    )
    # ProbMOEAD uses this value as the denominator of its adaptive theta
    # schedule. Keep it positive while controlling generations explicitly.
    termination_kwargs["total_function_evaluations"] = n_gen * pop_size
    model_seed = int(config.get("model_seed", config["train_seed"]))
    set_optimization_seed(model_seed)
    surrogate_problem = _build_kriging_surrogate(
        benchmark_problem,
        x_data,
        y_data,
        model_seed=model_seed,
    )
    offline_test_mse = _compute_offline_test_mse(
        benchmark_problem,
        config,
        lambda x_test: _predict_desdeo_surrogate(surrogate_problem, x_test),
        problem_name=problem_name,
    )
    # The class of the official driver ("Prob-MOEA/D (PBI)"): a neighbor is
    # replaced when the offspring is better with probability above 0.5.
    from desdeo_emo.EAs.ProbMOEAD import ProbMOEAD

    _install_prob_moead_official_selection()

    hv, obj_min, obj_max = metrics or _metric_context(
        problem_name,
        benchmark_problem,
        objective_values=config.get("metric_reference_values", y_data),
    )

    run_results = []
    for seed in seeds:
        seed_started = time.time()
        try:
            set_optimization_seed(seed)
            seed_initial_population = initial_population_from_offline_dataset(
                x_data, population_size=population_size, seed=seed
            )
            start_time = time.time()
            evolver = ProbMOEAD(
                surrogate_problem,
                use_surrogates=True,
                population_size=population_size,
                population_params={
                    "design": "InitSamples",
                    "init_pop": seed_initial_population.copy(),
                },
                **termination_kwargs,
            )
            _require_official_reference_vectors(evolver, population_size)
            if evolver.neighborhoods.shape[1] != 20:
                # The official selection reshapes its samples to 20 neighbors.
                raise ValueError(
                    "The official Prob-MOEA/D selection needs 20 neighbors; "
                    f"got {evolver.neighborhoods.shape[1]}."
                )
            _install_degenerate_range_guard(evolver)
            _install_problem_decision_repair(
                evolver.population,
                benchmark_problem,
                repair_population_add=False,
            )
            _install_discrete_desdeo_variation(
                evolver.population, benchmark_problem, seed, neighborhood=True,
            )
            # Theta follows the official class: theta_max times the share
            # of all evaluations done, the initial population included.
            recorded = _record_desdeo_generations(evolver, history_map.values())
            _run_with_official_adaptation(evolver, own_generations - 1)
            elapsed = time.time() - start_time
            run_counters = _validate_official_desdeo_budget(
                evolver,
                own_generations,
                population_size,
            )
            snapshots = {
                generation: recorded[own] for generation, own in history_map.items()
            }
            result = _evaluate_solution(
                benchmark_problem,
                evolver.population.individuals,
                evolver.population.objectives,
                hv,
                obj_min,
                obj_max,
                final_output_size=population_size,
            )
            _add_generation_history(
                result,
                snapshots,
                # As the final population: the objectives that the evolver holds.
                lambda snapshot: _evaluate_solution(
                    benchmark_problem, snapshot["X"], snapshot["F"],
                    hv, obj_min, obj_max, final_output_size=population_size,
                ),
                n_gen,
            )
            result.update(run_counters)
            result["offline_test_mse"] = float(offline_test_mse)
            result["seed"] = seed
            result["time"] = elapsed
            run_results.append(result)
            print_seed_result(
                result,
                seed=seed,
                elapsed=elapsed,
                problem_name=problem_name,
                method_name="Prob-MOEA/D",
            )
        except Exception as error:
            elapsed = time.time() - seed_started
            result = {
                "seed": seed,
                "time": elapsed,
                "solution_count": 0,
                "offline_test_mse": float(offline_test_mse),
                "mse_sur_real": np.nan,
                "sur_real_mse": np.nan,
                "hv_real": np.nan,
                "error_message": f"{type(error).__name__}: {error}",
            }
            run_results.append(result)
            print(f"Seed {seed} failed: {type(error).__name__}: {error}")
    return run_results


def _run_tgpr_mo_problem(problem_name, benchmark_problem, config, seeds, *, metrics=None):
    _require_official_pool(config)
    _activate_vendor(TGPR_VENDOR_ROOT)
    _install_gpy_numpy_compatibility()
    _install_tgpr_numeric_compatibility()
    from desdeo_emo.EAs.RVEA import RVEA
    from framework.treedGP_framework import run_treed_GP

    x_data, y_data = generate_offline_dataset(
        benchmark_problem,
        config,
        problem_name=problem_name,
    )
    model_seed = int(config.get("model_seed", config["train_seed"]))
    set_optimization_seed(model_seed)
    surrogate_problem, _, _ = run_treed_GP(
        x_data,
        y_data,
        benchmark_problem.xl,
        benchmark_problem.xu,
        robust_small_data=True,
        random_state=model_seed,
    )
    population_size = int(config.get("pop_size", POPULATION_SIZE))
    termination_kwargs = _desdeo_termination_kwargs(config.get("n_gen", 100))
    offline_test_mse = _compute_offline_test_mse(
        benchmark_problem,
        config,
        lambda x_test: _predict_desdeo_surrogate(surrogate_problem, x_test),
        problem_name=problem_name,
    )
    hv, obj_min, obj_max = metrics or _metric_context(
        problem_name,
        benchmark_problem,
        objective_values=config.get("metric_reference_values", y_data),
    )

    run_results = []
    for seed in seeds:
        seed_started = time.time()
        try:
            set_optimization_seed(seed)
            seed_initial_population = initial_population_from_offline_dataset(
                x_data,
                population_size=population_size,
                seed=seed,
            )
            start_time = time.time()
            evolver = _build_tgpr_rvea(
                RVEA,
                surrogate_problem,
                seed_initial_population,
                population_size=population_size,
                **termination_kwargs,
            )
            _install_exact_reference_vectors(
                evolver,
                benchmark_problem.n_obj,
                population_size,
            )
            _install_population_size_preserving_selection(
                evolver,
                population_size,
            )
            _install_complete_generation_time_penalty(
                evolver,
                restore_rvea_objective_factor=True,
            )
            _install_problem_decision_repair(
                evolver.population,
                benchmark_problem,
                repair_population_add=True,
            )
            _install_discrete_desdeo_variation(evolver.population, benchmark_problem, seed)
            snapshots = _record_desdeo_generations(
                evolver, config.get("history_generations")
            )
            while evolver.continue_evolution():
                evolver.iterate()
            elapsed = time.time() - start_time
            run_counters = _validate_official_desdeo_budget(
                evolver,
                config.get("n_gen", 100),
                population_size,
            )
            final_solution, final_obj = _fixed_desdeo_output(
                evolver, surrogate_problem, population_size
            )
            result = _evaluate_solution(
                benchmark_problem,
                final_solution,
                final_obj,
                hv,
                obj_min,
                obj_max,
                final_output_size=population_size,
            )
            _add_generation_history(
                result,
                snapshots,
                # As _fixed_desdeo_output: the surrogate means at the designs.
                lambda snapshot: _evaluate_solution(
                    benchmark_problem,
                    snapshot["X"],
                    _predict_desdeo_surrogate(surrogate_problem, snapshot["X"]),
                    hv, obj_min, obj_max, final_output_size=population_size,
                ),
                config.get("n_gen", 100),
            )
            result.update(run_counters)
            result["offline_test_mse"] = float(offline_test_mse)
            result["seed"] = seed
            result["time"] = elapsed
            run_results.append(result)
            print_seed_result(
                result,
                seed=seed,
                elapsed=elapsed,
                problem_name=problem_name,
                method_name="TGPR-MO",
            )
        except Exception as error:
            elapsed = time.time() - seed_started
            result = {
                "seed": seed,
                "time": elapsed,
                "solution_count": 0,
                "offline_test_mse": float(offline_test_mse),
                "mse_sur_real": np.nan,
                "sur_real_mse": np.nan,
                "hv_real": np.nan,
                "error_message": f"{type(error).__name__}: {error}",
            }
            run_results.append(result)
            print(f"Seed {seed} failed: {type(error).__name__}: {error}")
    return run_results


def _run_ddmoea_gan_problem(problem_name, benchmark_problem, config, seeds, *, metrics=None):
    _require_official_pool(config)
    from experiments.baseline.ddmoea_gan import (
        DDMOEAGANProblem,
        construct_surrogate_pool_with_gan,
        fit_discriminator_score_reference,
        initial_population_has_repeated_rows,
        surrogate_predict_with_ensemble,
        train_wgan_gp,
    )

    x_init, f_init = generate_offline_dataset(
        benchmark_problem,
        config,
        problem_name=problem_name,
    )
    discrete = problem_name in DISCRETE_BENCHMARK_PROBLEMS
    project_synthetic = None
    if discrete:
        from functools import partial

        from src.discrete_benchmark import project_discrete_decisions

        project_synthetic = partial(project_discrete_decisions, benchmark_problem)
    population_size = int(config.get("pop_size", POPULATION_SIZE))
    n_generations = int(config.get("n_gen", DDMOEA_GAN_N_GEN))
    x_min = x_init.min(axis=0)
    x_max = x_init.max(axis=0)
    f_min = f_init.min(axis=0)
    f_max = f_init.max(axis=0)
    x_normalized = 2.0 * (x_init - x_min) / (x_max - x_min + 1e-12) - 1.0
    f_normalized = 2.0 * (f_init - f_min) / (f_max - f_min + 1e-12) - 1.0
    joint_init = np.hstack([x_normalized, f_normalized])
    method_config = dict(config.get("ddmoea_gan") or {})

    # Train the stochastic surrogate exactly once per offline dataset.  Its
    # randomness is tied to model_seed (offline_seed by default), never to an
    # optimization seed used below.
    model_seed = int(config.get("model_seed", config["train_seed"]))
    set_optimization_seed(model_seed)
    generator, discriminator, device = train_wgan_gp(
        joint_init=joint_init,
        d_dim=joint_init.shape[1],
        n_obj=benchmark_problem.n_obj,
        n_epochs=2000,
        batch_size=64,
        gan_hidden_layers=int(method_config.get("gan_hidden_layers", 1)),
        lambda_gp=10.0,
        n_critic=5,
        lr=1e-4,
        verbose=False,
    )
    score_norm = str(method_config.get("score_norm", "data_minmax"))
    score_reference = (
        fit_discriminator_score_reference(discriminator, joint_init, device)
        if score_norm == "data_minmax"
        else None
    )
    surrogate_pools, norm_bounds = construct_surrogate_pool_with_gan(
        X_init=x_init,
        F_init=f_init,
        generator=generator,
        discriminator=discriminator,
        device=device,
        n_models=benchmark_problem.n_var,
        select_ratio=0.2,
        poly_degree=2,
        poly_ridge=bool(method_config.get("poly_ridge", False)),
        rbf_width=str(method_config.get("rbf_width", "paper")),
        rbf_center_cap=str(method_config.get("rbf_center_cap", "none")),
        lambda_rbfn=1e-6,
        accumulate_synthetic=bool(
            method_config.get("accumulate_synthetic", False)
        ),
        project_synthetic=project_synthetic,
        verbose=False,
    )
    x_min, x_max, f_min, f_max = norm_bounds
    dd_problem = DDMOEAGANProblem(
        n_var=benchmark_problem.n_var,
        n_obj=benchmark_problem.n_obj,
        xl=benchmark_problem.xl,
        xu=benchmark_problem.xu,
        surrogate_pools=surrogate_pools,
        discriminator=discriminator,
        device=device,
        x_min=x_min,
        x_max=x_max,
        f_min=f_min,
        f_max=f_max,
        alpha_critic=0.1,
        score_norm=score_norm,
        score_reference=score_reference,
    )
    offline_test_mse = _compute_offline_test_mse(
        benchmark_problem,
        config,
        lambda x_test: surrogate_predict_with_ensemble(x_test, surrogate_pools),
        problem_name=problem_name,
    )
    hv, obj_min, obj_max = metrics or _metric_context(
        problem_name,
        benchmark_problem,
        objective_values=config.get("metric_reference_values", f_init),
    )

    run_results = []
    for seed in seeds:
        seed_started = time.time()
        try:
            set_optimization_seed(seed)
            seed_initial_population = initial_population_from_offline_dataset(
                x_init, population_size=population_size, seed=seed
            )
            # An initial population can repeat a design.  pymoo 0.6 removes
            # those rows when duplicate elimination is enabled, leaving an
            # undersized first generation and fewer than pop_size*n_gen
            # surrogate evaluations.
            repeated_initial_rows = initial_population_has_repeated_rows(
                seed_initial_population
            )
            start_time = time.time()
            from src.offline_moo_adapter import get_offline_moo_repair

            ddmoea_repair = get_offline_moo_repair(benchmark_problem)
            algorithm_kwargs = dict(
                pop_size=population_size,
                sampling=seed_initial_population.copy(),
                crossover=SBX(prob=1.0, eta=20),
                mutation=polynomial_mutation(benchmark_problem.n_var, eta=20),
                eliminate_duplicates=not repeated_initial_rows,
            )
            if ddmoea_repair is not None:
                algorithm_kwargs["repair"] = ddmoea_repair
            if discrete:
                from src.discrete_benchmark import discrete_nsga2_operators, integer_decisions

                algorithm_kwargs.update(discrete_nsga2_operators(benchmark_problem))
                algorithm_kwargs["sampling"] = integer_decisions(seed_initial_population)
                algorithm_kwargs["eliminate_duplicates"] = False
            algorithm = NSGA2(**algorithm_kwargs)
            recorder = None
            if config.get("history_generations"):
                from src.generation_history import PopulationSnapshots

                # Copies the populations of the recorded generations only.
                recorder = PopulationSnapshots(config["history_generations"])
            result_minimize = minimize(
                dd_problem,
                algorithm,
                ("n_gen", n_generations),
                seed=seed,
                verbose=False,
                save_history=False,
                **({} if recorder is None else {"callback": recorder}),
            )
            elapsed = time.time() - start_time
            # The final live population, not only its non-dominated part.
            final_x = result_minimize.pop.get("X")
            actual_evaluations = int(result_minimize.algorithm.evaluator.n_eval)
            expected_evaluations = population_size * n_generations
            if actual_evaluations != expected_evaluations:
                raise RuntimeError(
                    f"Expected {expected_evaluations} surrogate evaluations; "
                    f"got {actual_evaluations}."
                )
            if len(final_x) != population_size:
                raise RuntimeError(
                    f"Expected final live population {population_size}; "
                    f"got {len(final_x)}."
                )
            # DDMOEAGANProblem.F is the critic-adjusted selection fitness.  It
            # must remain internal to optimization and is not a surrogate
            # objective prediction.  Recompute the ensemble mean at the fixed
            # final candidates for MSE/HV evaluation.
            final_surrogate_objectives = surrogate_predict_with_ensemble(
                final_x, surrogate_pools
            )
            result = _evaluate_solution(
                benchmark_problem,
                final_x,
                final_surrogate_objectives,
                hv,
                obj_min,
                obj_max,
                final_output_size=population_size,
            )
            _add_generation_history(
                result,
                None if recorder is None else recorder.snapshots,
                # As the final population: the ensemble mean at the designs.
                lambda snapshot: _evaluate_solution(
                    benchmark_problem,
                    snapshot["X"],
                    surrogate_predict_with_ensemble(snapshot["X"], surrogate_pools),
                    hv, obj_min, obj_max, final_output_size=population_size,
                ),
                n_generations,
            )
            result["optimizer_generation_count"] = int(n_generations)
            result["surrogate_evaluation_count"] = actual_evaluations
            result["offline_test_mse"] = float(offline_test_mse)
            result["seed"] = seed
            result["time"] = elapsed
            run_results.append(result)
            print_seed_result(
                result,
                seed=seed,
                elapsed=elapsed,
                problem_name=problem_name,
                method_name="DDMOEA-GAN",
            )
        except Exception as error:
            elapsed = time.time() - seed_started
            result = {
                "seed": seed,
                "time": elapsed,
                "solution_count": 0,
                "offline_test_mse": float(offline_test_mse),
                "mse_sur_real": np.nan,
                "sur_real_mse": np.nan,
                "hv_real": np.nan,
                "error_message": f"{type(error).__name__}: {error}",
            }
            run_results.append(result)
            print(f"Seed {seed} failed: {type(error).__name__}: {error}")
    return run_results
