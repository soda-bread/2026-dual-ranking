"""Two baseline settings that follow the official code, and one that does not.

Prob-MOEA/D's selection rule and TGPR-MO's leaf minimum and unclipped
prediction input follow
``offline_data_driven_moea@0b3d9ff`` and ``TreedGP_MOEA@bed51d9`` of
``github.com/industrial-optimization-group``.  The Kriging of Prob-RVEA and
Prob-MOEA/D stays the normalized model.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.baseline import batch_experiments as batch
from experiments.sample_size_common import current_protocol_version

# Git blob of desdeo_emo/selection/ProbMOEAD_select.py at the official commit.
OFFICIAL_SELECTION_BLOB = "7c9854f675b9d9d54088d11c9e27ba438776f1a6"


def _git_blob_hash(path):
    content = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def _selection_case(seed, n_objectives):
    """One offspring against its 20 neighbors; some samples fall below the ideal."""

    rng = np.random.default_rng(seed)
    population_size = 30
    objectives = rng.random((population_size, n_objectives))
    population = SimpleNamespace(
        objectives=objectives,
        uncertainity=0.2 * rng.random((population_size, n_objectives)) + 0.01,
        problem=SimpleNamespace(n_of_objectives=n_objectives),
    )
    vectors = SimpleNamespace(
        values=np.abs(rng.normal(size=(population_size, n_objectives))) + 0.05
    )
    return {
        "pop": population,
        "vectors": vectors,
        "ideal_point": objectives.min(axis=0),
        "current_neighborhood": rng.permutation(population_size)[:20],
        "offspring_fx": objectives[rng.integers(population_size)]
        + rng.normal(scale=0.05, size=n_objectives),
        "offspring_unc": 0.2 * rng.random(n_objectives) + 0.01,
        "theta_adaptive": float(rng.uniform(0.0, 500.0)),
    }


def _select(selection_module, case, seed):
    operator = selection_module.ProbMOEAD_select(case["pop"], SF_type="PBI")
    np.random.seed(seed)
    return np.asarray(operator.do(**case)).tolist()


class ProbMoeadOfficialSelectionTests(unittest.TestCase):
    def setUp(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        self.selection_module = importlib.import_module(
            "desdeo_emo.selection.ProbMOEAD_select"
        )
        self.official_class = importlib.import_module(
            "desdeo_emo.othertools.ProbabilityWrong"
        ).Probability_wrong

    def test_selection_file_is_the_official_one(self):
        path = (
            batch.PROB_VENDOR_ROOT
            / "desdeo_emo"
            / "selection"
            / "ProbMOEAD_select.py"
        )
        self.assertEqual(_git_blob_hash(path), OFFICIAL_SELECTION_BLOB)

    def test_batch_run_selects_as_the_official_statements_do(self):
        cases = [
            (_selection_case(seed, n_objectives), 100 + seed)
            for seed, n_objectives in ((1, 2), (2, 2), (3, 3), (4, 3), (5, 2))
        ]

        # The official statements, with only the figure and the print left out.
        class WithoutFigure(self.official_class):
            def plt_density(self, samples):
                return None

        self.selection_module.Probability_wrong = WithoutFigure
        self.selection_module.print = lambda *args, **kwargs: None
        official = [
            _select(self.selection_module, case, seed) for case, seed in cases
        ]

        batch._install_prob_moead_official_selection()
        self.assertIsNot(self.selection_module.Probability_wrong, WithoutFigure)
        installed = [
            _select(self.selection_module, case, seed) for case, seed in cases
        ]

        self.assertEqual(installed, official)
        # The cases must exercise the rule: some neighbors replaced, some kept.
        self.assertTrue(any(0 < len(selected) < 20 for selected in official))

    def test_pair_count_equals_the_official_pair_table(self):
        batch._install_prob_moead_official_selection()
        installed_class = self.selection_module.Probability_wrong
        arguments = dict(
            mean_values=np.zeros((1, 1)), stddev_values=np.ones((1, 1)), n_samples=200
        )
        installed, official = installed_class(**arguments), self.official_class(**arguments)
        rng = np.random.default_rng(7)
        for trial in range(40):
            a = rng.normal(size=200)
            b = rng.normal(loc=rng.normal(), size=200)
            if trial % 4 == 1:
                b[:80] = a[:80]  # ties do not count as "greater"
            if trial % 4 == 2:
                a[:3], b[:3] = np.inf, [np.inf, -np.inf, 0.0]
            if trial % 4 == 3:
                a[0], b[5] = np.nan, np.nan
            self.assertEqual(
                installed.compute_probability_wrong_MC(a, b),
                official.compute_probability_wrong_MC(a, b),
            )

    def test_installing_twice_keeps_the_first_installation(self):
        batch._install_prob_moead_official_selection()
        installed_class = self.selection_module.Probability_wrong
        batch._install_prob_moead_official_selection()
        self.assertIs(self.selection_module.Probability_wrong, installed_class)

    def test_official_selection_prints_nothing_once_installed(self):
        batch._install_prob_moead_official_selection()
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            _select(self.selection_module, _selection_case(9, 2), 9)
        self.assertEqual(printed.getvalue(), "")


class ProbKrigingTests(unittest.TestCase):
    def test_official_pool_kriging_is_the_normalized_model(self):
        # Prob-RVEA and Prob-MOEA/D share this builder.  The Kriging of the
        # official code (one length scale, no normalization, alpha=0) fails
        # on repeated offline rows and is deliberately not used.
        rng = np.random.default_rng(3)
        scale = np.array([1.0, 5.0, 20.0])
        x = rng.random((30, 3)) * scale
        y = np.column_stack(
            [np.sin(x[:, 0]) + 0.1 * x[:, 1], np.cos(0.2 * x[:, 2]) + x[:, 0]]
        )
        problem = SimpleNamespace(n_var=3, n_obj=2, xl=np.zeros(3), xu=scale)
        surrogate_problem = batch._build_kriging_surrogate(
            problem, x, y, model_seed=1
        )
        for objective in surrogate_problem.objectives:
            model = objective._model
            self.assertTrue(model.normalize_inputs)
            self.assertTrue(model.m.normalize_y)
            self.assertEqual(model.m.alpha, 1e-8)
            self.assertEqual(model.m.random_state, 1)
            self.assertEqual(np.shape(model.m.kernel.k2.length_scale), (3,))


class TgprOfficialLeafMinimumTests(unittest.TestCase):
    def setUp(self):
        batch._activate_vendor(batch.TGPR_VENDOR_ROOT)
        batch._install_gpy_numpy_compatibility()
        self.framework = importlib.import_module("framework.treedGP_framework")

    @staticmethod
    def _data(n_rows, n_var):
        rng = np.random.default_rng(5)
        x = rng.random((n_rows, n_var))
        g = 1.0 + 9.0 * x[:, 1:].mean(axis=1)
        return x, np.column_stack([x[:, 0], g * (1.0 - np.sqrt(x[:, 0] / g))])

    def _trees(self, n_rows, n_var):
        x, y = self._data(n_rows, n_var)
        with contextlib.redirect_stdout(io.StringIO()):
            problem = self.framework.build_surrogates(
                2, n_var, x, y, np.zeros(n_var), np.ones(n_var),
                robust_small_data=True, random_state=1,
            )
        return [objective._model for objective in problem.objectives]

    def test_leaf_minimum_is_ten_times_the_variables(self):
        for n_rows, n_var in ((100, 10), (100, 30), (50, 4), (1000, 30)):
            for model in self._trees(n_rows, n_var):
                self.assertEqual(model.min_samples_leaf, 10 * n_var)

    def test_tree_splits_only_from_twenty_rows_per_variable(self):
        for model in self._trees(100, 10):
            self.assertEqual(np.unique(model.samples_leaf_nodes).size, 1)
        for model in self._trees(100, 4):
            leaf_sizes = np.unique(model.samples_leaf_nodes, return_counts=True)[1]
            self.assertGreaterEqual(leaf_sizes.size, 2)
            self.assertGreaterEqual(leaf_sizes.min(), 40)

    def test_small_sample_gets_one_gp_on_every_row(self):
        n_rows, n_var = 60, 6
        x, y = self._data(n_rows, n_var)
        np.random.seed(1)
        with contextlib.redirect_stdout(io.StringIO()):
            problem, _, _ = self.framework.run_treed_GP(
                x, y, np.zeros(n_var), np.ones(n_var),
                robust_small_data=True, random_state=1,
            )
        for objective in problem.objectives:
            model = objective._model
            self.assertEqual(len(model.dict_gps), 1)
            self.assertEqual(int(model.total_point), n_rows)

    def test_the_surrogate_of_a_seed_is_reproducible(self):
        """The search that places the leaf GPs starts from seeded designs."""

        for root in (batch.TGPR_VENDOR_ROOT, batch.PROB_VENDOR_ROOT):
            batch._activate_vendor(root)
            module = importlib.import_module("desdeo_emo.population.CreateIndividuals")
            problem = SimpleNamespace(
                n_of_variables=3,
                get_variable_lower_bounds=lambda: np.zeros(3),
                get_variable_upper_bounds=lambda: np.ones(3),
            )
            np.random.seed(7)
            first = module.create_new_individuals("LHSDesign", problem, 20)
            np.random.seed(7)
            second = module.create_new_individuals("LHSDesign", problem, 20)
            np.testing.assert_array_equal(first, second)
        # Four variables and 200 rows: trees with several leaves.
        x, y = self._data(200, 4)
        models = []
        for _ in range(2):
            batch._activate_vendor(batch.TGPR_VENDOR_ROOT)
            batch._install_gpy_numpy_compatibility()
            framework = importlib.import_module("framework.treedGP_framework")
            batch.set_optimization_seed(3)
            with contextlib.redirect_stdout(io.StringIO()):
                problem, _, _ = framework.run_treed_GP(
                    x, y, np.zeros(4), np.ones(4), G_max=5,
                    robust_small_data=True, random_state=3,
                )
            models.append([
                sorted(objective._model.dict_gps) for objective in problem.objectives
            ])
        self.assertEqual(models[0], models[1])
        self.assertGreater(max(len(leaves) for leaves in models[0]), 1)

    def _building_evolver(self, n_rows, n_var, g_max):
        """The evolver of the search that places the leaf GPs."""

        x, y = self._data(n_rows, n_var)
        evolvers = []

        class RecordingRVEA(self.framework.RVEA):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                evolvers.append(self)

        np.random.seed(1)
        with (
            patch.object(self.framework, "RVEA", RecordingRVEA),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.framework.run_treed_GP(
                x, y, np.zeros(n_var), np.ones(n_var), G_max=g_max,
                robust_small_data=True, random_state=1,
            )
        evolver, = evolvers
        return evolver

    def test_one_generation_follows_every_round_of_leaf_gps(self):
        evolver = self._building_evolver(60, 2, 3)
        rounds = evolver._iteration_counter
        self.assertGreaterEqual(rounds, 1)
        self.assertEqual(evolver._current_gen_count, rounds * (3 + 1))

    def test_building_search_takes_the_settings_of_the_final_search(self):
        x, y = self._data(60, 2)
        seen = []

        def prepare(evolver):
            seen.append(evolver.reference_vectors.number_of_vectors)

        with contextlib.redirect_stdout(io.StringIO()):
            self.framework.run_treed_GP(
                x, y, np.zeros(2), np.ones(2), G_max=2,
                robust_small_data=True, random_state=1,
                rvea_kwargs={"lattice_resolution": 99}, prepare_evolver=prepare,
            )
        self.assertEqual(seen, [100])
        # Without the two arguments the search is the official one.
        self.assertEqual(
            self._building_evolver(60, 2, 2).reference_vectors.number_of_vectors, 50
        )

    def test_building_search_of_a_discrete_problem(self):
        from src.opt_problem import build_problem

        continuous = SimpleNamespace(name="zdt1", n_obj=2)
        kwargs, _ = batch._tgpr_building_search(continuous, 1)
        self.assertEqual(kwargs, {"lattice_resolution": 99})
        self.assertEqual(
            batch._tgpr_building_search(SimpleNamespace(name="dtlz2", n_obj=3), 1)[0],
            {"lattice_resolution": 13},
        )
        problem = build_problem(problem_name="bikp50")
        kwargs, prepare = batch._tgpr_building_search(problem, 1)
        designs = kwargs["population_params"]["init_pop"]
        self.assertEqual(kwargs["population_size"], 100)
        self.assertEqual(designs.shape, (100, problem.n_var))
        # Valid designs of the problem, which its operators need.
        np.testing.assert_array_equal(designs, np.round(designs))
        self.assertTrue(np.all((designs >= problem.xl) & (designs <= problem.xu)))
        population = SimpleNamespace(recombination=None, add=lambda *a, **k: None)
        prepare(SimpleNamespace(population=population))
        self.assertIsNotNone(population.recombination)

    def test_leaf_gps_are_placed_by_the_official_loop(self):
        # At most N / (10 * n_var) rounds, a number that is not rounded.
        evolver = self._building_evolver(50, 2, 2)
        self.assertEqual(evolver.n_iterations, 2.5)
        self.assertEqual(evolver._iteration_counter, 3)
        # The rounds end early only after the fifth, when the last two found
        # no leaf without a GP.
        evolver = self._building_evolver(160, 2, 2)
        self.assertEqual(evolver.n_iterations, 8.0)
        self.assertGreaterEqual(evolver._iteration_counter, 6)
        self.assertLessEqual(evolver._iteration_counter, 8)

    def test_query_outside_the_training_rows_is_not_clipped(self):
        batch._install_tgpr_numeric_compatibility()
        model = self._trees(60, 3)[0]
        fitted_tree = model.regr
        seen = []

        def predict(X):
            seen.append(np.array(X, dtype=float))
            return fitted_tree.predict(X=X)

        model.regr = SimpleNamespace(predict=predict, apply=fitted_tree.apply)
        # The training rows lie in [0, 1]; these queries lie outside, as the
        # official code predicts them.
        queries = np.array([[1.5, -0.4, 0.5], [0.2, 0.3, 2.0]])
        mean, _ = model.predict(queries)
        np.testing.assert_allclose(seen[0], model._transform_inputs(queries))
        self.assertGreater(seen[0].max(), 1.0)
        self.assertLess(seen[0].min(), 0.0)
        self.assertTrue(np.all(np.isfinite(mean)))


class ProbOfficialMutationInputTests(unittest.TestCase):
    def test_child_outside_the_bounds_is_mutated_where_it_lies(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module(
            "desdeo_emo.recombination.BoundedPolynomialMutation"
        )
        # The variable mutates upwards (miu >= 0.5) by delta.
        mutation = module.BP_mutation(np.zeros(1), np.ones(1), ProM=1.0)
        child, miu = -0.1, 0.99
        draws = iter([np.array([[0.0]]), np.array([[miu]])])
        with patch.object(np.random, "random", lambda shape: next(draws)):
            mutated = mutation.do(np.array([[child]]))
        delta = 1 - (2 * (1 - miu) + 2 * (miu - 0.5) * child**21) ** (1 / 21)
        # Clipped before the mutation, the child would end at 0.0 + delta.
        self.assertAlmostEqual(mutated[0, 0], child + delta)
        self.assertGreater(mutated[0, 0], 0.0)

    def test_children_end_within_the_bounds(self):
        batch._activate_vendor(batch.PROB_VENDOR_ROOT)
        module = importlib.import_module(
            "desdeo_emo.recombination.BoundedPolynomialMutation"
        )
        np.random.seed(1)
        children = np.random.uniform(-3.0, 4.0, size=(500, 4))
        children[0, 0] = np.nan
        with np.errstate(invalid="ignore"):
            mutated = module.BP_mutation(np.zeros(4), np.ones(4)).do(children)
        self.assertTrue(np.all((mutated >= 0.0) & (mutated <= 1.0)))


class BaselineProtocolVersionTests(unittest.TestCase):
    def test_changed_baselines_have_their_own_revision(self):
        expected = {
            "Prob-RVEA": (
                "official_mutation_input_v1+official_reference_vectors_v1"
                "+official_time_penalty_v1+reference_vector_adaptation_v1"
                "+official_variable_population_v1+unguarded_adaptation_v1"
                "+lattice_100_two_objectives_v1+n_gen_generations_v1"
            ),
            "Prob-MOEA/D": (
                "official_probability_selection_v1+official_mutation_input_v1"
                "+official_reference_vectors_v1+unguarded_adaptation_v1"
                "+lattice_100_two_objectives_v1+n_gen_generations_v1"
            ),
            "TGPR-MO": (
                "official_leaf_minimum_v1+official_prediction_input_v1"
                "+official_time_penalty_v1+official_reference_vectors_v1"
                "+official_refresh_generation_v1+official_variable_population_v1"
                "+official_gp_building_loop_v1+ten_iterations_v1"
                "+lattice_100_two_objectives_v1+n_gen_generations_v1"
                "+building_search_as_final_v1"
            ),
            "DDMOEA-GAN": "paper_algorithm1_eq10_wgan_batches_v1+crossover_1overd_v1",
        }
        for method, revision in expected.items():
            version = current_protocol_version("official_pool", method, "zdt1")
            self.assertIn(f"+{revision}", version)

    def test_the_removed_lhs_mode_has_no_protocol(self):
        with self.assertRaises(ValueError):
            current_protocol_version("lhs", "Prob-RVEA", "zdt1")
        for runner in (
            batch._run_prob_rvea_problem,
            batch._run_prob_moead_problem,
            batch._run_tgpr_mo_problem,
            batch._run_ddmoea_gan_problem,
        ):
            for config in ({"dataset_source": "lhs"}, {}):
                with self.assertRaises(ValueError):
                    runner("zdt1", None, config, [1])
        # Without the experiment runner there is no offline data to run on.
        with self.assertRaises(RuntimeError):
            batch.generate_offline_dataset(None, {})


if __name__ == "__main__":
    unittest.main()
