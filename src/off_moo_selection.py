"""Selection code of Off-MOO-Bench, copied from the official repository.

Source: ``utils.py`` of https://github.com/lamda-bbo/offline-moo at commit
64773b5 (2026-12-02).  The upstream experiment scripts call
``get_quantile_solutions`` on the true objectives of a returned set before
they score its 75th and 50th percentile hypervolume.

The functions below are the upstream ones, statement for statement.  They are
copied, not imported, because the submodule in ``external/offline-moo`` is
pinned before upstream commit 03c0867 (2026-12-01), which fixed the rows that
the selection returns from the last front.

``get_N_nondominated_indices`` is the function of ``off_moo_bench/utils.py``
at the same commit.  Upstream's ParetoFlow selection calls it, and the pinned
submodule holds it without that fix as well.

One line differs from upstream: ``tkwargs`` keeps the tensors on the CPU, where
upstream moves them to the GPU when there is one.  The crowding distance of a
returned set is a few hundred numbers, and the evaluation runs inside the worker
processes of the experiment runners.
"""

from typing import List

import numpy as np
import torch
from pymoo.util.misc import find_duplicates
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

tkwargs = {
    "device": torch.device("cpu"),
    "dtype": torch.float32,
}

now_fronts = None


def calc_crowding_distance(F) -> np.ndarray:
    if isinstance(F, list) or isinstance(F, np.ndarray):
        F = torch.tensor(F).to(**tkwargs)

    n_points, n_obj = F.shape

    # sort each column and get index
    I = torch.argsort(F, dim=0, descending=False)

    # sort the objective space values for the whole matrix
    F_sorted = torch.gather(F, 0, I)

    # calculate the distance from each point to the last and next
    inf_tensor = torch.full((1, n_obj), float("inf"), device=F.device, dtype=F.dtype)
    neg_inf_tensor = torch.full(
        (1, n_obj), float("-inf"), device=F.device, dtype=F.dtype
    )
    dist = torch.cat([F_sorted, inf_tensor], dim=0) - torch.cat(
        [neg_inf_tensor, F_sorted], dim=0
    )

    # calculate the norm for each objective - set to NaN if all values are equal
    norm = torch.max(F_sorted, dim=0).values - torch.min(F_sorted, dim=0).values
    norm[norm == 0] = float("nan")

    # prepare the distance to last and next vectors
    dist_to_last, dist_to_next = dist[:-1], dist[1:]
    dist_to_last, dist_to_next = dist_to_last / norm, dist_to_next / norm

    # if we divide by zero because all values in one column are equal replace by none
    dist_to_last[torch.isnan(dist_to_last)] = 0.0
    dist_to_next[torch.isnan(dist_to_next)] = 0.0

    # sum up the distance to next and last and norm by objectives - also reorder from sorted list
    J = torch.argsort(I, dim=0, descending=False)
    crowding_dist = (
        torch.sum(
            torch.gather(dist_to_last, 0, J) + torch.gather(dist_to_next, 0, J), dim=1
        )
        / n_obj
    )

    return crowding_dist.detach().cpu().numpy()


def _get_fronts(Y_all):
    global now_fronts
    if now_fronts is not None:
        return now_fronts
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    fronts = NonDominatedSorting().do(Y_all, return_rank=True)[0]
    now_fronts = fronts
    return fronts


def get_N_nondominated_index(Y_all, num_ret, is_all_data=False) -> List[int]:
    assert num_ret >= 0
    if num_ret == 0:
        return []
    if is_all_data:
        fronts = _get_fronts(Y_all)
    else:
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

        fronts = NonDominatedSorting().do(
            Y_all, return_rank=True, n_stop_if_ranked=num_ret
        )[0]
    indices_cnt = 0
    indices_select = []
    for front in fronts:
        if indices_cnt + len(front) < num_ret:
            indices_cnt += len(front)
            indices_select += [int(i) for i in front]
        else:
            n_keep = num_ret - indices_cnt
            F = Y_all[front]

            from pymoo.util.misc import find_duplicates

            is_unique = np.where(np.logical_not(find_duplicates(F, epsilon=1e-32)))[0]

            _F = F[is_unique]
            _d = calc_crowding_distance(_F)

            d = np.zeros(len(front))
            d[is_unique] = _d
            I = np.argsort(d)[-n_keep:]
            indices_select += [int(front[i]) for i in I]
            break

    return indices_select


def get_N_nondominated_indices(Y, num_ret, fronts=None) -> List[int]:
    assert num_ret >= 0
    if num_ret == 0:
        return []
    if fronts is None:
        fronts = NonDominatedSorting().do(
            Y, return_rank=True, n_stop_if_ranked=num_ret
        )[0]
    indices_cnt = 0
    indices_select = []
    for front in fronts:
        if indices_cnt + len(front) < num_ret:
            indices_cnt += len(front)
            indices_select += [int(i) for i in front]
        else:
            n_keep = num_ret - indices_cnt
            F = Y[front]

            is_unique = np.where(np.logical_not(find_duplicates(F, epsilon=1e-32)))[0]

            _F = F[is_unique]
            _d = calc_crowding_distance(_F)

            d = np.zeros(len(front))
            d[is_unique] = _d
            I = np.argsort(d)[-n_keep:]
            indices_select += [int(front[i]) for i in I]
            break

    return indices_select


def get_quantile_solutions(Y_all: np.ndarray, quantile) -> np.ndarray:
    assert 0 < quantile < 1
    n = len(Y_all)
    n_remove = int(n * (1 - quantile))
    indices_to_remove = get_N_nondominated_index(Y_all, n_remove)
    indices_to_keep = np.ones(n)
    indices_to_keep[indices_to_remove] = 0
    return Y_all[np.where(indices_to_keep == 1)[0]]
