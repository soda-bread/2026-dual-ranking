"""Focused tests for the paper and small-data DDMOEA/GAN switches."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.linear_model import LinearRegression, RidgeCV

from experiments.baseline.ddmoea_gan import (
    Discriminator,
    Generator,
    RBFN,
    build_poly_models,
    confidence_adjusted_fitness,
    construct_surrogate_pool_with_gan,
    discriminator_confidence_score,
    initial_population_has_repeated_rows,
    paper_critical_fitness,
    resolve_critic_form,
    train_wgan_gp,
)


class ArchitectureTests(unittest.TestCase):
    def test_paper_generator_and_discriminator(self):
        generator = Generator(n_var=30, n_obj=2)
        discriminator = Discriminator(n_var=30, n_obj=2)
        generator_linears = [
            layer for layer in generator.net if isinstance(layer, torch.nn.Linear)
        ]
        discriminator_linears = [
            layer
            for layer in discriminator.net
            if isinstance(layer, torch.nn.Linear)
        ]
        self.assertEqual(generator.latent_dim, 30)
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in generator_linears],
            [(30, 30), (30, 32)],
        )
        self.assertEqual(
            [
                (layer.in_features, layer.out_features)
                for layer in discriminator_linears
            ],
            [(32, 30), (30, 1)],
        )


class SurrogateSwitchTests(unittest.TestCase):
    def test_polynomial_ridge_switch(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(size=(50, 6))
        y = rng.normal(size=(50, 2))
        bounds = x.min(axis=0), x.max(axis=0)
        _, paper_regs = build_poly_models(x, y, *bounds, ridge=False)
        _, ridge_regs = build_poly_models(x, y, *bounds, ridge=True)
        self.assertTrue(all(isinstance(model, LinearRegression) for model in paper_regs))
        self.assertTrue(all(isinstance(model, RidgeCV) for model in ridge_regs))
        self.assertTrue(all(model.alpha_ >= 1e-3 for model in ridge_regs))

    def test_crossover_and_mutation_probabilities_of_the_paper(self):
        from experiments.baseline.batch_experiments import _ddmoea_gan_crossover
        from src.evolution import polynomial_mutation

        crossover = _ddmoea_gan_crossover(30)
        self.assertAlmostEqual(crossover.prob.value, 1 / 30)
        self.assertEqual(crossover.eta.value, 20)
        mutation = polynomial_mutation(30, eta=20)
        self.assertAlmostEqual(mutation.prob_var.value, 1 / 30)
        self.assertEqual(mutation.eta.value, 20)
        # One variable: every pair is crossed.
        self.assertEqual(_ddmoea_gan_crossover(1).prob.value, 1.0)
        with self.assertRaises(ValueError):
            _ddmoea_gan_crossover(0)

    def test_discrete_crossover_takes_the_probability_of_the_paper(self):
        from experiments.baseline.batch_experiments import _ddmoea_gan_discrete_operators
        from src.discrete_benchmark import discrete_nsga2_operators
        from src.opt_problem import build_problem

        for name in ("bitsp20", "bikp50", "c10mop1"):
            problem = build_problem(problem_name=name)
            benchmark = discrete_nsga2_operators(problem)
            operators = _ddmoea_gan_discrete_operators(problem)
            self.assertGreater(benchmark["crossover"].prob.value, 0.5)
            self.assertAlmostEqual(operators["crossover"].prob.value, 1 / problem.n_var)
            # Only the probability changes.
            self.assertIs(type(operators["crossover"]), type(benchmark["crossover"]))
            self.assertEqual(sorted(operators), sorted(benchmark))
        # A sequence task has no crossover, and gets none.
        problem = build_problem(problem_name="regex")
        self.assertEqual(_ddmoea_gan_discrete_operators(problem)["crossover"].prob.value, 0.0)

    def test_paper_equation_is_used_unless_an_offline_objective_is_negative(self):
        self.assertEqual(resolve_critic_form("auto", np.array([0.0, 2.0])), "paper")
        self.assertEqual(resolve_critic_form("auto", np.array([0.0, -0.1])), "shifted")
        self.assertEqual(resolve_critic_form("shifted", np.array([0.0, 2.0])), "shifted")
        # One form per problem, also when the subset has no negative row.
        self.assertEqual(resolve_critic_form("auto", np.array([0.1]), "re37"), "shifted")
        self.assertEqual(resolve_critic_form("auto", np.array([0.1]), "zdt1"), "paper")
        with self.assertRaises(ValueError):
            resolve_critic_form("other", np.array([0.0]))
        np.testing.assert_allclose(
            paper_critical_fitness([[2.0, 10.0], [4.0, 0.0]], [[1.0], [0.5]], 0.1),
            [[1.8, 9.0], [3.8, 0.0]],
        )
        # The printed equation would make a credible negative design worse.
        self.assertGreater(paper_critical_fitness([[-2.0]], [[1.0]])[0, 0], -2.0)

    def test_every_critic_step_draws_a_real_batch(self):
        joint = np.random.default_rng(6).uniform(-1, 1, size=(20, 4))
        draws = []
        randint = np.random.randint

        def recording_randint(*args, **kwargs):
            draws.append(randint(*args, **kwargs))
            return draws[-1]

        with patch.object(np.random, "randint", recording_randint):
            train_wgan_gp(joint, 4, 2, n_epochs=3, n_critic=5, batch_size=8, verbose=False)
        self.assertEqual(len(draws), 15)

    def test_critical_fitness_rewards_confidence_with_nonzero_minimum(self):
        prediction = np.array([[0.2], [0.8]])
        confidence = np.ones_like(prediction)
        adjusted = confidence_adjusted_fitness(
            prediction,
            confidence,
            f_min=np.array([0.5]),
            f_max=np.array([1.5]),
            alpha_critic=0.1,
        )
        self.assertTrue(np.all(adjusted < prediction))
        np.testing.assert_allclose(adjusted[:, 0], [0.13, 0.67])

    def test_critical_fitness_rewards_confidence_for_negative_objectives(self):
        prediction = np.array([[-2.0]])
        adjusted = confidence_adjusted_fitness(
            prediction,
            confidence=np.array([[1.0]]),
            f_min=np.array([-3.0]),
            f_max=np.array([1.0]),
            alpha_critic=0.1,
        )
        self.assertLess(float(adjusted[0, 0]), float(prediction[0, 0]))

    def test_mean_distance_width_and_center_cap(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(5, 8))
        y = rng.normal(size=5)
        model = RBFN(
            n_centers=8,
            width="mean_distance",
            center_cap="half_train",
        ).fit(x, y)
        self.assertEqual(model.n_centers_, 2)
        self.assertGreater(model.sigma_, 0.0)
        self.assertAlmostEqual(model.gamma_, 1.0 / (2.0 * model.sigma_**2))
        self.assertGreater(model.activation_mean_, 0.0)

    def test_rbfn_fits_paper_bias_term(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(12, 3))
        y = np.full(12, 4.25)
        model = RBFN(n_centers=3, lambda_reg=1e-6).fit(x, y)
        prediction, _ = model.predict(x)
        np.testing.assert_allclose(prediction[:, 0], y, atol=1e-6)
        self.assertAlmostEqual(float(model.bias[0]), 4.25, places=5)

    def test_repeated_initializer_disables_pymoo_duplicate_elimination(self):
        unique = np.arange(12, dtype=float).reshape(4, 3)
        repeated = np.vstack((unique, unique[:2]))
        self.assertFalse(initial_population_has_repeated_rows(unique))
        self.assertTrue(initial_population_has_repeated_rows(repeated))

    def test_repeated_n50_initializer_preserves_10000_evaluation_budget(self):
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        class ToyProblem(Problem):
            def __init__(self):
                super().__init__(
                    n_var=2,
                    n_obj=2,
                    xl=np.zeros(2),
                    xu=np.ones(2),
                )

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = np.column_stack(
                    (x[:, 0], 1.0 - x[:, 0] + x[:, 1])
                )

        rng = np.random.default_rng(10)
        fifty_rows = rng.random((50, 2))
        initial_population = np.vstack((fifty_rows, fifty_rows))
        algorithm = NSGA2(
            pop_size=100,
            sampling=initial_population,
            eliminate_duplicates=not initial_population_has_repeated_rows(
                initial_population
            ),
        )
        result = minimize(
            ToyProblem(),
            algorithm,
            ("n_gen", 100),
            seed=1,
            verbose=False,
        )
        self.assertEqual(result.algorithm.evaluator.n_eval, 10_000)
        self.assertEqual(len(result.pop), 100)

    def test_bagging_and_literal_accumulation(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(size=(10, 2))
        y = np.column_stack((x[:, 0] ** 2, x[:, 1] ** 2))
        generator = Generator(2, 2)
        discriminator = Discriminator(2, 2)

        torch.manual_seed(7)
        bagged, _ = construct_surrogate_pool_with_gan(
            x,
            y,
            generator,
            discriminator,
            torch.device("cpu"),
            n_models=3,
            accumulate_synthetic=False,
            verbose=False,
        )
        torch.manual_seed(7)
        accumulated, _ = construct_surrogate_pool_with_gan(
            x,
            y,
            generator,
            discriminator,
            torch.device("cpu"),
            n_models=3,
            accumulate_synthetic=True,
            verbose=False,
        )
        self.assertEqual(
            [model.model.n_samples_fit_ for model in bagged[0]], [12, 12, 12]
        )
        self.assertEqual(
            [model.model.n_samples_fit_ for model in accumulated[0]],
            [12, 14, 16],
        )

    def test_data_relative_score_normalization(self):
        class FirstCoordinate(torch.nn.Module):
            def forward(self, joint):
                return joint[:, :1]

        confidence = discriminator_confidence_score(
            x=np.array([[0.0], [0.5], [1.0]]),
            y_pred=np.zeros((3, 1)),
            discriminator=FirstCoordinate(),
            device=torch.device("cpu"),
            x_min=np.array([0.0]),
            x_max=np.array([1.0]),
            f_min=np.array([0.0]),
            f_max=np.array([1.0]),
            score_norm="data_minmax",
            score_reference=(-1.0, 1.0),
        )
        np.testing.assert_allclose(confidence[:, 0], [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
