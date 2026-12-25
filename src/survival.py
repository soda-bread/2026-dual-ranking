"""Survival operators for the primary and other_MOEA experiments."""

from __future__ import annotations

import numpy as np
from moocore import hv_contributions
from pymoo.algorithms.moo.nsga3 import (
    ReferenceDirectionSurvival,
    associate_to_niches,
    calc_niche_count,
    niching,
)
from pymoo.core.survival import Survival
from pymoo.operators.survival.rank_and_crowding.metrics import get_crowding_function
from pymoo.util.misc import intersect
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.randomized_argsort import randomized_argsort

from src.metrics import normalize_objectives

# Reference point of the SMS-EMOA hypervolume selection, in the objective
# space normalized by the current survival pool.
_SMS_EMOA_REFERENCE = 1.1


def _rank_and_crowd(
    pop,
    F_rank,
    F_crowd,
    n_survive,
    random_state,
    *,
    nds,
    crowding_func,
):
    """Select survivors without consuming RNG after the population is full."""

    F_rank = np.asarray(F_rank, dtype=float)
    F_crowd = np.asarray(F_crowd, dtype=float)
    if F_rank.ndim != 2 or F_crowd.ndim != 2:
        raise ValueError("ranking and crowding objectives must be 2D arrays.")
    if len(F_rank) != len(pop) or len(F_crowd) != len(pop):
        raise ValueError("ranking and crowding objectives must align with pop.")
    if not np.all(np.isfinite(F_rank)) or not np.all(np.isfinite(F_crowd)):
        raise ValueError("ranking and crowding objectives must be finite.")
    n_survive = len(pop) if n_survive is None else int(n_survive)
    if not 0 <= n_survive <= len(pop):
        raise ValueError("n_survive must be between zero and population size.")
    if n_survive == 0:
        return pop[[]]

    survivors = []
    fronts = nds.do(F_rank, n_stop_if_ranked=n_survive)
    for rank, front in enumerate(fronts):
        indices = np.arange(len(front))
        n_remove = max(0, len(survivors) + len(front) - n_survive)
        crowding = crowding_func.do(F_crowd[front, :], n_remove=n_remove)
        if n_remove:
            indices = randomized_argsort(
                crowding,
                order="descending",
                method="numpy",
                random_state=random_state,
            )[:-n_remove]

        for local_index, population_index in enumerate(front):
            pop[population_index].set("rank", rank)
            pop[population_index].set("crowding", crowding[local_index])
        survivors.extend(front[indices])
        if len(survivors) >= n_survive:
            break
    return pop[np.asarray(survivors[:n_survive], dtype=int)]


class Survival_standard(Survival):
    def __init__(self, nds=None, crowding_func="cd"):
        super().__init__(filter_infeasible=True)
        self.nds = nds if nds is not None else NonDominatedSorting()
        self.crowding_func = get_crowding_function(crowding_func)

    def _do(self, problem, pop, *args, random_state=None, n_survive=None, **kwargs):
        F = pop.get("F").astype(float, copy=False)
        return _rank_and_crowd(
            pop,
            F,
            F,
            n_survive,
            random_state,
            nds=self.nds,
            crowding_func=self.crowding_func,
        )


class Survival_dr(Survival):
    """Original concatenated mean/upper-bound DR survival."""

    def __init__(
        self,
        nds=None,
        crowding_func="cd",
        alpha_f1=1,
        alpha_f2=1,
        alpha=None,
        alphas=None,
    ):
        super().__init__(filter_infeasible=True)
        self.nds = nds if nds is not None else NonDominatedSorting()
        self.crowding_func = get_crowding_function(crowding_func)
        self.alpha_f1 = alpha_f1
        self.alpha_f2 = alpha_f2
        self.alpha = alpha
        self.alphas = None if alphas is None else np.asarray(alphas, dtype=float)

    def _do(self, problem, pop, *args, random_state=None, n_survive=None, **kwargs):
        F = pop.get("F").astype(float, copy=False)
        if self.alpha is not None:
            quantile_name = {0.8: "F_q80", 0.9: "F_q90", 0.95: "F_q95"}.get(
                self.alpha
            )
            if quantile_name is None:
                raise ValueError(
                    "alpha must be one of 0.8, 0.9, 0.95 for quantile DR."
                )
            F_upper = pop.get(quantile_name).astype(float, copy=False)
            if F_upper.shape != F.shape:
                raise ValueError("Upper-quantile predictions must match F.")
            if not np.all(np.isfinite(F_upper)):
                raise ValueError("Upper-quantile predictions must be finite.")
        else:
            F_std = pop.get("std").astype(float, copy=False)
            alphas = (
                self.alphas
                if self.alphas is not None
                else np.array([self.alpha_f1, self.alpha_f2], dtype=float)
            )
            if alphas.shape != (F.shape[1],):
                raise ValueError(
                    "Expected one DR alpha per objective; "
                    f"received {alphas.shape} for {F.shape[1]} objectives."
                )
            F_upper = F + alphas * F_std
        return _rank_and_crowd(
            pop,
            np.concatenate([F, F_upper], axis=1),
            F,
            n_survive,
            random_state,
            nds=self.nds,
            crowding_func=self.crowding_func,
        )


# Compatibility for notebooks and external scripts written before the public
# method-category name was shortened from ``dual-ranking`` to ``dr``.
Survival_dual_ranking = Survival_dr


class Survival_eb_shrinkage(Survival):
    """Three-regime empirical-Bayes dual-view survival (``ebu_dr``)."""

    def __init__(
        self,
        m,
        tau2,
        c,
        s2max,
        signal,
        *,
        view="concat",
        uninformative="sigma",
        nds=None,
        crowding_func="cd",
    ):
        super().__init__(filter_infeasible=True)
        self.m = np.asarray(m, dtype=float).reshape(-1)
        self.tau2 = np.asarray(tau2, dtype=float).reshape(-1)
        self.c = np.asarray(c, dtype=float).reshape(-1)
        self.s2max = np.asarray(s2max, dtype=float).reshape(-1)
        self.signal = np.asarray(signal, dtype=bool).reshape(-1)
        if not (
            self.m.shape
            == self.tau2.shape
            == self.c.shape
            == self.s2max.shape
            == self.signal.shape
        ):
            raise ValueError("EBU-DR parameters must have one value per objective.")
        if np.any(self.tau2 < 0) or np.any(self.c < 0) or np.any(self.s2max < 0):
            raise ValueError("tau2, c, and s2max must be non-negative.")
        if view != "concat":
            raise ValueError("The formal EBU-DR path supports view='concat' only.")
        if uninformative != "sigma":
            raise ValueError(
                "The formal EBU-DR path supports uninformative='sigma' only."
            )
        self.view = view
        self.uninformative = uninformative
        self.nds = nds if nds is not None else NonDominatedSorting()
        self.crowding_func = get_crowding_function(crowding_func)

    def adjusted(self, F, std):
        F = np.asarray(F, dtype=float)
        std = np.asarray(std, dtype=float)
        if F.ndim != 2 or std.shape != F.shape:
            raise ValueError("F and std must be aligned 2D arrays.")
        if F.shape[1] != len(self.m):
            raise ValueError("EBU-DR parameters do not match objective count.")
        if not np.all(np.isfinite(F)) or not np.all(np.isfinite(std)):
            raise ValueError("F and std must be finite.")
        std = np.maximum(std, 0.0)
        s2 = np.minimum(std**2, self.s2max[None, :])
        denominator = self.tau2[None, :] + self.c[None, :] * s2
        shrinkage = np.ones_like(F)
        active = self.c[None, :] * s2 > 0
        np.divide(
            self.tau2[None, :],
            denominator,
            out=shrinkage,
            where=active,
        )
        adjusted = self.m[None, :] + shrinkage * (F - self.m[None, :])
        adjusted[:, ~self.signal] = std[:, ~self.signal]
        return adjusted

    def _ranking_objectives(self, F, adjusted):
        return np.concatenate([F, adjusted], axis=1)

    def _do(self, problem, pop, *args, random_state=None, n_survive=None, **kwargs):
        F = pop.get("F").astype(float, copy=False)
        std = pop.get("std").astype(float, copy=False)
        return _rank_and_crowd(
            pop,
            self._ranking_objectives(F, self.adjusted(F, std)),
            F,
            n_survive,
            random_state,
            nds=self.nds,
            crowding_func=self.crowding_func,
        )


class Survival_ebu_only_sort(Survival_eb_shrinkage):
    """Sort on EBU-adjusted objectives while retaining raw F in the population."""

    def _ranking_objectives(self, F, adjusted):
        return adjusted


class Survival_nsga3_ebu(ReferenceDirectionSurvival):
    """Use hybrid ranks and NSGA-III's original-objective reference directions."""

    def __init__(self, ref_dirs, ebu):
        super().__init__(ref_dirs)
        self.ebu = ebu

    def _do(self, problem, pop, n_survive, random_state=None, **kwargs):
        raw, std = pop.get("F", "std")
        hybrid = self.ebu._ranking_objectives(raw, self.ebu.adjusted(raw, std))
        fronts, ranks = self.ebu.nds.do(hybrid, return_rank=True, n_stop_if_ranked=n_survive)
        self.norm.update(raw, nds=fronts[0])

        ordered = np.concatenate(fronts)
        pop = pop[ordered]
        niches, distances, distance_matrix = associate_to_niches(
            raw[ordered], self.ref_dirs, self.norm.ideal_point, self.norm.nadir_point,
        )
        pop.set("rank", ranks[ordered], "niche", niches, "dist_to_niche", distances)

        first_front = np.arange(len(fronts[0]))
        closest = np.unique(distance_matrix[:, np.unique(niches)].argmin(axis=0))
        representatives = intersect(first_front, closest)
        self.opt = pop[representatives] if len(representatives) else pop[first_front]
        if len(pop) <= n_survive:
            return pop

        split_at = len(pop) - len(fronts[-1])
        niche_counts = calc_niche_count(len(self.ref_dirs), niches[:split_at])
        selected = niching(
            pop[split_at:], n_survive - split_at, niche_counts,
            niches[split_at:], distances[split_at:], random_state=random_state,
        )
        return pop[np.concatenate((np.arange(split_at), split_at + np.asarray(selected, dtype=int)))]


class Survival_sms_emoa(Survival):
    """Use exact original-objective HV contributions for either ranking view."""

    def __init__(self, ebu=None):
        super().__init__(filter_infeasible=True)
        self.ebu = ebu
        self.nds = NonDominatedSorting()

    def _do(self, problem, pop, *args, n_survive=None, **kwargs):
        raw = pop.get("F")
        ranking = raw
        if self.ebu is not None:
            ranking = self.ebu._ranking_objectives(raw, self.ebu.adjusted(raw, pop.get("std")))
        survivors = []
        remaining = n_survive
        for rank, front in enumerate(self.nds.do(ranking, n_stop_if_ranked=n_survive)):
            pop[front].set("rank", rank)
            if len(front) > remaining:
                # Use the merged survival pool to keep offspring inside the reference point.
                obj_min, obj_max = raw.min(axis=0), raw.max(axis=0)
                varying = obj_max > obj_min
                raw_front = raw[front]
                values = np.zeros(raw_front.shape, dtype=float)
                values[:, varying] = normalize_objectives(
                    raw_front[:, varying], obj_min[varying], obj_max[varying],
                )
                ref_point = np.full(raw.shape[1], _SMS_EMOA_REFERENCE)
                while len(front) > remaining:
                    # A hybrid front may contain dominated points in the raw space.
                    index = hv_contributions(values, ref=ref_point, ignore_dominated=False).argmin()
                    front = np.delete(front, index)
                    values = np.delete(values, index, axis=0)
            survivors.append(front)
            remaining -= len(front)
        return pop[np.concatenate(survivors)]


class Survival_ebu_only(Survival_eb_shrinkage):
    """Single EBU view; the problem transforms F before mating and survival.

    Raw surrogate predictions remain available as F_sur for reporting.  Never
    shrink F again here: it already contains the adjusted objectives.
    """

    def objective_transform(self, F, std):
        return self.adjusted(F, std)

    def _do(self, problem, pop, *args, random_state=None, n_survive=None, **kwargs):
        F = pop.get("F").astype(float, copy=False)
        return _rank_and_crowd(
            pop, F, F, n_survive, random_state,
            nds=self.nds, crowding_func=self.crowding_func,
        )
