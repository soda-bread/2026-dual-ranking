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

    def test_complete_cases_rank_every_method_on_the_same_tasks(self):
        from src.off_moo_statistics import complete_cases

        seeds = {
            1: pd.DataFrame(
                {"zdt1": [0.9, 0.8, 0.1], "zdt2": [0.9, 0.8, 0.1], "re21": [0.5, 0.6, np.nan]},
                index=["A", "B", "C"],
            ),
            2: pd.DataFrame(
                {"zdt1": [0.9, np.nan, 0.1], "zdt2": [0.7, 0.8, 0.1], "re21": [0.5, 0.6, 0.1]},
                index=["A", "B", "C"],
            ),
        }
        types = {"zdt1": "Synthetic", "zdt2": "Synthetic", "re21": "RE Suite"}
        blanked = complete_cases(seeds)
        # A task that one method misses in a seed is blank for all methods there.
        self.assertTrue(blanked[1]["re21"].isna().all())
        self.assertTrue(blanked[2]["zdt1"].isna().all())
        self.assertEqual(int(blanked[1].notna().sum().sum() + blanked[2].notna().sum().sum()), 12)
        # The input is not changed, and complete tables come back as they are.
        self.assertEqual(seeds[1].loc["A", "re21"], 0.5)
        full = {0: seeds[1].fillna(0.0)}
        pd.testing.assert_frame_equal(complete_cases(full)[0], full[0])

        ranks = average_ranks(seeds, types, only_complete_cases=True)
        ranks = ranks.set_index(["task_type", "method"])
        # Seed 1 ranks ZDT1 and ZDT2, seed 2 ranks ZDT2 and RE21.
        per_seed = {"A": [1.0, 2.0], "B": [2.0, 1.0], "C": [3.0, 3.0]}
        for method, values in per_seed.items():
            row = ranks.loc[(ALL_TASKS, method)]
            self.assertAlmostEqual(row["mean_rank"], np.mean(values))
            self.assertEqual((row["seeds"], row["cells"], row["cells_total"]), (2, 4, 6))
        self.assertEqual(ranks.loc[("RE Suite", "A"), "seeds"], 1)
        self.assertEqual(tuple(ranks.loc[("RE Suite", "A"), ["cells", "cells_total"]]), (1, 2))
        # The upstream rule ranks every method on the tasks it has.
        upstream = average_ranks(seeds, types).set_index(["task_type", "method"])
        self.assertEqual(
            {m: upstream.loc[(ALL_TASKS, m), "cells"] for m in "ABC"}, {"A": 6, "B": 5, "C": 5}
        )
        # B misses ZDT1 in seed 2, where it would be second: 1.5 instead of 1.67 ...
        self.assertAlmostEqual(upstream.loc[(ALL_TASKS, "B"), "mean_rank"], np.mean([5 / 3, 1.0]))
        # ... and C, last everywhere, moves up to second on that task.
        self.assertAlmostEqual(upstream.loc[(ALL_TASKS, "C"), "mean_rank"], np.mean([3.0, 8 / 3]))

    def test_a_method_without_the_metric_does_not_blank_the_others(self):
        from src.off_moo_statistics import complete_cases

        # D(best) and PCD have no surrogate and no error to be ranked by.
        seeds = {
            seed: pd.DataFrame({"zdt1": [0.2, 0.4, np.nan]}, index=["A", "B", "PCD"])
            for seed in (1, 2)
        }
        self.assertEqual(int(complete_cases(seeds)[1].notna().sum().sum()), 2)
        ranks = average_ranks(
            seeds, {"zdt1": "Synthetic"}, larger_is_better=False, only_complete_cases=True,
        ).set_index(["task_type", "method"])
        self.assertEqual(ranks.loc[(ALL_TASKS, "A"), "mean_rank"], 1.0)
        self.assertEqual(ranks.loc[(ALL_TASKS, "PCD"), "seeds"], 0)


if __name__ == "__main__":
    unittest.main()
