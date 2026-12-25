#!/usr/bin/env python3
"""Build official oracles and compare them with the official training data.

Each selected problem is built through the same path as the experiments. The
first training designs are evaluated twice and compared with the official
objective values, so a missing asset, a non-reproducible oracle, or a dataset
that disagrees with its oracle shows up before any job is submitted.
"""

import argparse
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_problem(name, rows):
    from src.offline_moo_adapter import evaluate_offline_moo_objectives_and_feasibility
    from src.official_pool import load_official_pool

    task, arrays = load_official_pool(name)
    x, y = arrays["X_pool"][:rows], arrays["Y_pool"][:rows]
    first, _ = evaluate_offline_moo_objectives_and_feasibility(task.problem, x)
    second, _ = evaluate_offline_moo_objectives_and_feasibility(task.problem, x)
    finite = np.isfinite(first).all(axis=1)
    span = arrays["Y_pool"].max(axis=0) - arrays["Y_pool"].min(axis=0)
    gap = np.abs(first[finite] - y[finite]).max(axis=0) / span if finite.any() else np.full(y.shape[1], np.nan)
    return {
        "shape": (task.problem.n_var, task.problem.n_obj),
        "finite": int(finite.sum()),
        "repeatable": bool(np.array_equal(first, second, equal_nan=True)),
        "gap": gap,
    }


def main(argv=None):
    from src.problem_specs import DISCRETE_DEFAULT_PROBLEMS, canonical_problem_name

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problems", help="comma-separated names; default: the default discrete suite")
    parser.add_argument("--rows", type=int, default=50, help="official training designs to evaluate")
    args = parser.parse_args(argv)
    names = (
        [canonical_problem_name(name) for name in args.problems.split(",") if name.strip()]
        if args.problems
        else list(DISCRETE_DEFAULT_PROBLEMS)
    )

    failures = 0
    for name in names:
        try:
            result = check_problem(name, args.rows)
        except Exception as error:  # report every problem before exiting
            failures += 1
            print(f"{name}: FAILED | {type(error).__name__}: {error}", flush=True)
            continue
        if not result["repeatable"]:
            failures += 1
        gap = ", ".join(f"{value:.2e}" for value in result["gap"])
        print(
            f"{name}: n_var={result['shape'][0]} n_obj={result['shape'][1]} | "
            f"finite={result['finite']}/{args.rows} | repeatable={result['repeatable']} | "
            f"max |oracle - official| / official range = [{gap}]",
            flush=True,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
