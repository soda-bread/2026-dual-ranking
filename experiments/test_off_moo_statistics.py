from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.off_moo_statistics import (
    ALL_TASKS,
    OTHER_TASK_TYPE,
    UPSTREAM_DEFINITIONS,
    average_ranks,
    mean_std,
    task_type,
    upstream,
)


class UpstreamStatisticsTests(unittest.TestCase):
    def test_the_definitions_are_those_of_the_upstream_script(self):
        official = upstream()
        for name in UPSTREAM_DEFINITIONS[1:]:
            function = getattr(official, name)
            self.assertTrue(function.__code__.co_filename.endswith("process_results.py"), name)
        self.assertEqual(
            list(official.TASK_SET_PARTITION),
            ["Synthetic", "MONAS", "MORL", "MOCO", "Sci-Design", "RE Suite", "Placement"],
        )

    def test_task_types_of_the_benchmark_problems(self):
        expected = {
            "zdt1": "Synthetic", "dtlz7": "Synthetic", "vlmop2": "Synthetic",
            "re21": "RE Suite", "re37": "RE Suite",
            # Upstream lists the portfolio task with the combinatorial ones.
            "mo-portfolio": "MOCO", "bitsp20": "MOCO", "bikp50": "MOCO", "bicvrp100": "MOCO",
            "c10mop1": "MONAS", "in1kmop1": "MONAS", "nb201_test": "MONAS",
            "regex": "Sci-Design", "zinc": "Sci-Design",
            "not-a-benchmark-task": OTHER_TASK_TYPE,
        }
        self.assertEqual({name: task_type(name) for name in expected}, expected)

    def test_mean_and_population_standard_deviation(self):
        values = [4.2, 4.6, 4.1, 4.9]
        mean, std = mean_std(values)
        self.assertAlmostEqual(mean, np.mean(values))
        self.assertAlmostEqual(std, np.std(values, ddof=0))
        self.assertNotAlmostEqual(std, np.std(values, ddof=1))
        self.assertEqual(mean_std([3.5]), (3.5, 0.0))

    def test_average_rank_of_one_seed_table(self):
        # The table of one seed, as upstream ranks it.
        table = pd.DataFrame(
            {"zdt1": [0.9, 0.9, 0.1], "zdt2": [0.2, 0.8, np.nan], "re21": [0.5, 0.4, 0.3]},
            index=["A", "B", "C"],
        )
        types = {"zdt1": "Synthetic", "zdt2": "Synthetic", "re21": "RE Suite"}
        ranks = average_ranks({0: table}, types).set_index(["task_type", "method"])
        # zdt1: A and B tie for 1.5; zdt2: B first, A second, C unranked.
        expected = {
            ("Synthetic", "A"): 1.75, ("Synthetic", "B"): 1.25, ("Synthetic", "C"): 3.0,
            ("RE Suite", "A"): 1.0, ("RE Suite", "B"): 2.0, ("RE Suite", "C"): 3.0,
            (ALL_TASKS, "A"): 1.5, (ALL_TASKS, "B"): 1.5, (ALL_TASKS, "C"): 3.0,
        }
        self.assertEqual(ranks["mean_rank"].to_dict(), expected)
        # One seed: upstream reports a standard deviation of zero.
        self.assertEqual(set(ranks["std_rank"]), {0.0})
        self.assertEqual(set(ranks["seeds"]), {1})
        # The task types keep upstream's order, with the rank over all tasks last.
        self.assertEqual(
            list(dict.fromkeys(ranks.index.get_level_values("task_type"))),
            ["Synthetic", "RE Suite", ALL_TASKS],
        )

    def test_mean_and_std_of_the_seeds_and_smaller_is_better(self):
        seeds = {
            1: pd.DataFrame({"zdt1": [0.1, 0.2, 0.3]}, index=["A", "B", "C"]),
            2: pd.DataFrame({"zdt1": [0.3, 0.2, 0.1]}, index=["A", "B", "C"]),
            # A method without a result in a seed is left out of that seed.
            3: pd.DataFrame({"zdt1": [0.3, np.nan, 0.1]}, index=["A", "B", "C"]),
        }
        types = {"zdt1": "Synthetic"}
        larger = average_ranks(seeds, types).set_index(["task_type", "method"])
        per_seed = {"A": [3, 1, 1], "B": [2, 2], "C": [1, 3, 2]}
        for method, values in per_seed.items():
            row = larger.loc[(ALL_TASKS, method)]
            self.assertAlmostEqual(row["mean_rank"], np.mean(values))
            self.assertAlmostEqual(row["std_rank"], np.std(values))
            self.assertEqual(row["seeds"], len(values))
        smaller = average_ranks(seeds, types, larger_is_better=False)
        smaller = smaller.set_index(["task_type", "method"])
        per_seed = {"A": [1, 3, 2], "B": [2, 2], "C": [3, 1, 1]}
        for method, values in per_seed.items():
            self.assertAlmostEqual(smaller.loc[(ALL_TASKS, method), "mean_rank"], np.mean(values))

    def test_no_seed_gives_an_empty_table(self):
        self.assertTrue(average_ranks({}, {}).empty)


if __name__ == "__main__":
    unittest.main()
