"""Initial population of the Off-MOO-Bench solvers.

This is ``Solver._get_sampling`` of upstream
``off_moo_baselines/mo_solver/base.py`` with ``pop_init_method="nds"``, the
setting of every upstream experiment: the offline rows in
non-dominated-sorting order, cut to the population size, and filled up with
upstream's ``lhs`` function when the offline dataset has fewer rows.
"""

from __future__ import annotations

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from src.offline_moo_adapter import (
    ensure_offline_moo_on_path,
    repair_offline_moo_decisions,
)
from src.problem_specs import DISCRETE_BENCHMARK_PROBLEMS


def nds_order(y, count):
    """Indices of the first ``count`` rows of ``y``, front after front."""

    fronts = NonDominatedSorting().do(np.asarray(y, dtype=float))
    return np.concatenate(fronts)[: int(count)]


def upstream_lhs(n_var, count, seed):
    """``count`` rows of upstream's ``lhs`` in the unit box.

    Upstream draws them from numpy's global stream, which its run seeds once.
    Here the stream is seeded for this call and restored afterwards, so the
    rows depend only on ``seed``.
    """

    ensure_offline_moo_on_path()
    from off_moo_baselines.mo_solver.external import lhs

    saved_state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        return lhs(int(n_var), int(count))
    finally:
        np.random.set_state(saved_state)


def official_initial_population(problem, x_offline, y_offline, pop_size, seed):
    """Designs that an Off-MOO-Bench solver starts from on the offline rows.

    The fill-up rows of a continuous problem are upstream's ``lhs`` rows mapped
    to the problem bounds.  ``lhs`` returns real numbers, so a discrete problem
    is filled up with uniformly drawn valid designs instead.  The repair of the
    problem is applied as pymoo applies it to the initial population of the
    upstream solver.
    """

    x_offline = np.asarray(x_offline)
    y_offline = np.asarray(y_offline, dtype=float)
    pop_size = int(pop_size)
    if x_offline.ndim != 2 or len(x_offline) == 0:
        raise ValueError("x_offline must be a non-empty 2D array.")
    if y_offline.ndim != 2 or len(y_offline) != len(x_offline):
        raise ValueError("y_offline must hold one row of objectives per design.")
    if pop_size < 1:
        raise ValueError("pop_size must be positive.")

    initial = x_offline[nds_order(y_offline, pop_size)]
    shortage = pop_size - len(initial)
    if getattr(problem, "name", None) in DISCRETE_BENCHMARK_PROBLEMS:
        if shortage > 0:
            from src.discrete_benchmark import sample_discrete_decisions

            extra = sample_discrete_decisions(
                problem, shortage, np.random.default_rng(int(seed))
            )
            initial = np.vstack((initial, extra))
        return initial
    if shortage > 0:
        lower = np.asarray(problem.xl, dtype=float)
        upper = np.asarray(problem.xu, dtype=float)
        unit = upstream_lhs(x_offline.shape[1], shortage, seed)
        initial = np.vstack((initial, lower + unit * (upper - lower)))
    return repair_offline_moo_decisions(problem, initial)
