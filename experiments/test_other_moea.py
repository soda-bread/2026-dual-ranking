import unittest
from unittest.mock import patch

import numpy as np
from moocore import hv_contributions
from pymoo.algorithms.moo.nsga3 import ReferenceDirectionSurvival
from pymoo.core.population import Population
from pymoo.core.problem import Problem

from experiments.method_registry import ALL_METHOD_SPECS
from experiments.run_all import parse_args
from experiments.sample_size_common import current_protocol_version
from src.survival import Survival_eb_shrinkage, Survival_nsga3_ebu, Survival_sms_emoa


class OtherMoeaComparisonTests(unittest.TestCase):
    def test_default_comparison_pairs_all_three_optimizers_for_each_surrogate(self):
        args = parse_args(["--problems", "zdt1", "--dry-run"], other_moea=True)
        # BNN is left out of every default plan on the user's decision.
        expected = {
            (family, optimizer, variant)
            for family in ("gpr_rbf", "gpr_matern", "qr")
            for optimizer in ("NSGA-II", "NSGA-III", "SMS-EMOA")
            for variant in ("normal", "ebu_dr")
        }
        specs = [ALL_METHOD_SPECS[method] for method in args.methods]
        self.assertEqual(len(specs), len(expected))
        self.assertEqual({(spec.family, spec.optimizer_name, spec.category) for spec in specs}, expected)
        self.assertTrue(args.paired_resume)
        selected = parse_args(
            ["--problems", "zdt1", "--dry-run", "--methods", "BNN + SMS-EMOA + EBU-DR"],
            other_moea=True,
        )
        self.assertEqual(selected.methods, ["BNN + SMS-EMOA + EBU-DR"])

    def test_only_sms_emoa_receives_the_merged_pool_hv_protocol(self):
        for optimizer in ("NSGA-II", "NSGA-III", "SMS-EMOA"):
            for suffix in ("", " + EBU-DR"):
                method = f"GPR-Matern + {optimizer}{suffix}"
                with self.subTest(method=method):
                    version = current_protocol_version("official_pool", method)
                    self.assertEqual("sms_emoa_merged_pool_hv_v1" in version, optimizer == "SMS-EMOA")


class OtherMoeaSurvivalTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem(n_var=2, n_obj=2)
        self.raw = np.array([[2.0, 0.5], [0.0, 0.0], [1.0, 1.0]])
        self.std = np.array([[0.0, 3.0], [3.0, 0.0], [1.0, 1.0]])
        self.ref_dirs = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])

    def population(self):
        return Population.new(F=self.raw.copy(), std=self.std, index=np.arange(len(self.raw)))

    def ebu(self, signal):
        return Survival_eb_shrinkage(np.zeros(2), np.ones(2), np.zeros(2), np.ones(2), [signal] * 2)

    def test_nsga3_ranks_on_the_hybrid_and_retains_original_predictions(self):
        survival = Survival_nsga3_ebu(self.ref_dirs, self.ebu(signal=False))
        pop = self.population()
        survivors = survival.do(self.problem, pop, n_survive=2, random_state=np.random.default_rng(7))
        np.testing.assert_array_equal(pop.get("rank"), [0, 0, 0])
        np.testing.assert_array_equal(survivors.get("F"), self.raw[survivors.get("index")])
        self.assertEqual(len(survivors), 2)

    def test_nsga3_matches_native_survival_when_the_views_agree(self):
        normal = ReferenceDirectionSurvival(self.ref_dirs)
        ebu = Survival_nsga3_ebu(self.ref_dirs, self.ebu(signal=True))
        expected = normal.do(self.problem, self.population(), n_survive=2, random_state=np.random.default_rng(7))
        actual = ebu.do(self.problem, self.population(), n_survive=2, random_state=np.random.default_rng(7))
        np.testing.assert_array_equal(actual.get("index"), expected.get("index"))
        np.testing.assert_array_equal(actual.get("niche"), expected.get("niche"))

    def test_sms_emoa_uses_exact_contributions_on_hybrid_front_with_dominated_points(self):
        survival = Survival_sms_emoa(self.ebu(signal=False))
        pop = self.population()
        survivors = survival.do(self.problem, pop, n_survive=2)
        np.testing.assert_array_equal(pop.get("rank"), [0, 0, 0])
        # The two dominated points contribute zero HV and the first is removed.
        np.testing.assert_array_equal(survivors.get("index"), [1, 2])

    def test_sms_emoa_hv_bounds_cover_offspring_and_handle_constant_objectives(self):
        problem = Problem(n_var=2, n_obj=3)
        raw = np.array([[0.0, 2.0, 4.0], [0.01, 0.01, 4.0], [2.0, 0.0, 4.0]])
        parent_min = np.array([0.009, 0.009, 4.0])
        parent_max = np.array([0.011, 0.011, 4.0])
        ebu = Survival_eb_shrinkage(np.zeros(3), np.ones(3), np.zeros(3), np.ones(3), np.ones(3, dtype=bool))

        for variant in (None, ebu):
            with self.subTest(ebu=variant is not None):
                pop = Population.new(F=raw.copy(), std=np.ones_like(raw))
                with patch("src.survival.hv_contributions", wraps=hv_contributions) as contributions:
                    survivors = Survival_sms_emoa(variant).do(
                        problem, pop, n_survive=2, ideal=parent_min, nadir=parent_max,
                    )
                self.assertEqual(len(survivors), 2)
                contributions.assert_called_once()
                values = contributions.call_args.args[0]
                np.testing.assert_allclose(values, [[0.0, 1.0, 0.0], [0.005, 0.005, 0.0], [1.0, 0.0, 0.0]])
                np.testing.assert_array_equal(contributions.call_args.kwargs["ref"], [1.1, 1.1, 1.1])


if __name__ == "__main__":
    unittest.main()
