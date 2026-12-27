"""Result statistics of Off-MOO-Bench, computed by the official code.

``process_results.py`` of https://github.com/lamda-bbo/offline-moo writes the
result tables of the benchmark:

* **Mean and Std.**  The mean and the standard deviation of a method's
  hypervolume on a task over the seeds (``get_statistics``).  The standard
  deviation is the population one (``numpy.std``).
* **Rank.**  Within one seed the methods are ranked on every task, the larger
  hypervolume first and ties sharing the average rank.  A method's ranks are
  averaged over the tasks of a task type and over all tasks
  (``calculate_avg_rank_for_single_df``).  The table reports the mean and the
  standard deviation of these averages over the seeds
  (``calculate_mean_std``).  A method without a result on a task has no rank
  there, and the other methods are ranked among themselves.

The functions and the task types (``TASK_SET_PARTITION``) are executed from the
submodule in ``external/offline-moo``.  Importing the script would create
result directories and stop without a ``results`` directory, so only the
definitions listed in ``UPSTREAM_DEFINITIONS`` are executed.
"""

from __future__ import annotations

import ast
import types
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

UPSTREAM_DEFINITIONS = (
    "TASK_SET_PARTITION",
    "get_statistics",
    "calculate_avg_rank_for_single_df",
    "calculate_mean_std",
)
# Upstream's column for the rank over the tasks of all types.
ALL_TASKS = "Avg. Rank"
# Problems that are not Off-MOO-Bench tasks.
OTHER_TASK_TYPE = "Other"
# ``calculate_mean_std`` returns its two numbers in one string.
_SEPARATOR = "$\\pm$"
RANK_FIELDS = ["method", "task_type", "mean_rank", "std_rank", "seeds", "cells", "cells_total"]


@lru_cache(maxsize=1)
def upstream():
    """The definitions of upstream ``process_results.py`` named above."""

    from src.offline_moo_adapter import offline_moo_root

    root = offline_moo_root()
    namespace = {"np": np, "pd": pd}
    with warnings.catch_warnings():
        # The upstream strings hold "\p", which Python reports when compiling.
        warnings.simplefilter("ignore")
        # ``from off_moo_bench.task_set import *`` of the upstream script.
        task_set = root / "off_moo_bench" / "task_set.py"
        exec(compile(task_set.read_text(encoding="utf-8"), str(task_set), "exec"), namespace)
        script = root / "process_results.py"
        tree = ast.parse(script.read_text(encoding="utf-8"))
        wanted = [
            node for node in tree.body
            if (
                isinstance(node, ast.FunctionDef)
                and node.name in UPSTREAM_DEFINITIONS
            ) or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id in UPSTREAM_DEFINITIONS
                    for target in node.targets
                )
            )
        ]
        exec(compile(ast.Module(body=wanted, type_ignores=[]), str(script), "exec"), namespace)
    missing = [name for name in UPSTREAM_DEFINITIONS if name not in namespace]
    if missing:
        raise RuntimeError(f"{script} does not define {missing}.")
    return types.SimpleNamespace(**{name: namespace[name] for name in UPSTREAM_DEFINITIONS})


def task_type(problem):
    """Upstream task type of a problem of this repository."""

    from src.official_pool import official_task_name

    try:
        task = official_task_name(problem)
    except ValueError:
        return OTHER_TASK_TYPE
    for name, tasks in upstream().TASK_SET_PARTITION.items():
        if task in tasks:
            return name
    return OTHER_TASK_TYPE


def mean_std(values):
    """Upstream ``get_statistics`` of the values of the runs of one method on one task."""

    mean, std = upstream().get_statistics(np.asarray(values, dtype=float))
    return float(mean), float(std)


def complete_cases(seed_tables):
    """The tables with every task blanked that not all methods have in a seed.

    Upstream ranks a seed on every task among the methods that have a result
    there, and averages a method's ranks over the tasks it has.  With a
    missing result the methods are then averaged over different tasks, and
    on the task that one method misses the others move up: a method that
    would rank last where it has no result gets a better average, and so do
    its competitors.  In the tables returned here a task enters a seed's
    ranking only when every method that takes part has a result on it, so
    all average ranks of a seed are over the same tasks.  A method takes part
    when it has a result in any seed (a method without a surrogate has no
    error to be ranked by).  With complete results the tables are unchanged.
    """

    tables = {seed: table.astype(float) for seed, table in seed_tables.items()}
    if not tables:
        return tables
    has_result = [table.notna().any(axis=1) for table in tables.values()]
    taking_part = has_result[0]
    for flags in has_result[1:]:
        taking_part = taking_part | flags
    blanked = {}
    for seed, table in tables.items():
        complete = table.loc[taking_part[taking_part].index].notna().all(axis=0)
        table = table.copy()
        table.loc[:, ~complete.to_numpy()] = np.nan
        blanked[seed] = table
    return blanked


def average_ranks(seed_tables, task_types, *, larger_is_better=True, only_complete_cases=False):
    """Upstream average ranks of the methods.

    ``seed_tables`` maps every seed to a table of one metric with the methods
    as rows and the tasks as columns; all tables have the same rows and
    columns, and a missing result is NaN.  ``task_types`` maps a task to its
    task type.  Returns one row per method and task type, ``ALL_TASKS``
    included: the mean and the standard deviation over the seeds of the
    method's average rank, and the number of seeds that gave it one.
    ``cells`` counts the (seed, task) pairs on which the method is ranked,
    of the ``cells_total`` pairs of the task type.

    ``only_complete_cases`` ranks the tables of ``complete_cases``, so that a
    missing result changes no method's average rank relative to the others.
    """

    if only_complete_cases:
        seed_tables = complete_cases(seed_tables)
    official = upstream()
    present = set(task_types.values())
    groups = [name for name in official.TASK_SET_PARTITION if name in present]
    groups += sorted(present.difference(groups))
    columns = [*groups, ALL_TASKS]
    seed_ranks = {}
    with warnings.catch_warnings():
        # pandas renamed ``DataFrame.applymap``, which upstream calls.
        warnings.simplefilter("ignore", FutureWarning)
        for seed, table in seed_tables.items():
            # Upstream ranks the larger value first; an error is better when smaller.
            table = table.astype(float) if larger_is_better else -table.astype(float)
            ranks = pd.DataFrame(index=table.index, columns=columns, dtype=float)
            for name in groups:
                tasks = [task for task in table.columns if task_types[task] == name]
                ranks[name] = official.calculate_avg_rank_for_single_df(table[tasks])
            ranks[ALL_TASKS] = official.calculate_avg_rank_for_single_df(table)
            seed_ranks[seed] = ranks
    if not seed_ranks:
        return pd.DataFrame(columns=RANK_FIELDS)
    text = official.calculate_mean_std(seed_ranks)
    seeds = sum(ranks.notna().astype(int) for ranks in seed_ranks.values())
    group_tasks = {
        name: [task for task in task_types if task_types[task] == name] for name in groups
    }
    group_tasks[ALL_TASKS] = list(next(iter(seed_tables.values())).columns)
    records = []
    for method in text.index:
        for name in columns:
            cell = text.at[method, name]
            if isinstance(cell, str):
                mean, std = (float(part) for part in cell.split(_SEPARATOR))
            else:
                mean = std = np.nan
            tasks = [task for task in group_tasks[name] if task in group_tasks[ALL_TASKS]]
            cells = sum(
                int(table.loc[method, tasks].notna().sum()) for table in seed_tables.values()
            )
            records.append((
                method, name, mean, std, int(seeds.at[method, name]),
                cells, len(tasks) * len(seed_tables),
            ))
    return pd.DataFrame.from_records(records, columns=RANK_FIELDS)
