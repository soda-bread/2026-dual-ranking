"""Focused regression tests for Prob-MOEA/D compatibility handling."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.baseline.batch_experiments import (
    _apply_re24_prob_moead_reference_vector_fallback,
)


class Re24ReferenceVectorFallbackTests(unittest.TestCase):
    @staticmethod
    def _evolver(fitness):
        return SimpleNamespace(
            population=SimpleNamespace(fitness=np.asarray(fitness, dtype=float)),
            _ref_vectors_are_focused=False,
        )

    def test_re24_degenerate_objective_activates_fallback(self):
        evolver = self._evolver([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])

        applied = _apply_re24_prob_moead_reference_vector_fallback(
            evolver,
            "re24",
        )

        self.assertTrue(applied)
        self.assertTrue(evolver._ref_vectors_are_focused)

    def test_other_problem_is_unchanged_even_when_degenerate(self):
        evolver = self._evolver([[1.0, 0.0], [2.0, 0.0]])

        applied = _apply_re24_prob_moead_reference_vector_fallback(
            evolver,
            "re23",
        )

        self.assertFalse(applied)
        self.assertFalse(evolver._ref_vectors_are_focused)

    def test_re24_with_valid_ranges_is_unchanged(self):
        evolver = self._evolver([[1.0, 0.0], [2.0, 1.0]])

        applied = _apply_re24_prob_moead_reference_vector_fallback(
            evolver,
            "RE24",
        )

        self.assertFalse(applied)
        self.assertFalse(evolver._ref_vectors_are_focused)


if __name__ == "__main__":
    unittest.main()
