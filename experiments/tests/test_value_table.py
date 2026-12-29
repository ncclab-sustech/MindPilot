"""Run with: python -m unittest discover experiments/tests"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from value_table import ValueTable


class ValueTableTest(unittest.TestCase):
    def setUp(self):
        self.embeds = np.random.default_rng(0).normal(size=(30, 8))
        self.unit = self.embeds / np.linalg.norm(self.embeds, axis=1, keepdims=True)

    def reference_update(self, scores, indices, rewards, alpha, beta, top_k):
        """Eqs. (1) and (2) written out with loops"""
        n = len(scores)
        order = sorted(range(len(indices)), key=lambda a: -rewards[a])[:top_k]
        best = [indices[a] for a in order]
        direct = list(scores)
        for a in order:
            i = indices[a]
            direct[i] = (1 - alpha) * scores[i] + alpha * rewards[a]
        result = []
        for j in range(n):
            spread = 0
            for i in best:
                s = [float(self.unit[i] @ self.unit[l]) for l in range(n)]
                spread += direct[i] * np.exp(s[j]) / sum(np.exp(s))
            result.append((1 - beta) * direct[j] + beta / len(best) * spread)
        return np.array(result)

    def test_update_equals_the_equations(self):
        table = ValueTable(self.embeds, alpha=0.3, beta=0.2, top_k=3)
        np.testing.assert_allclose(table.scores, 1 / 30)
        rng, scores = np.random.default_rng(1), table.scores.copy()
        for _ in range(4):
            indices = rng.choice(30, size=6, replace=False).tolist()
            rewards = rng.uniform(0.3, 0.9, size=6).tolist()
            scores = self.reference_update(scores, indices, rewards, 0.3, 0.2, 3)
            table.update(indices, rewards)
            np.testing.assert_allclose(table.scores, scores, rtol=1e-12)
        scaled = np.exp(scores / scores.std())
        np.testing.assert_allclose(table.probabilities(), scaled / scaled.sum(), rtol=1e-9)
        seven = np.exp(scores[:7] / scores[:7].std())  # the SD is that of the images that can be drawn
        np.testing.assert_allclose(table.probabilities(range(7)), seven / seven.sum(), rtol=1e-9)

    def test_repeated_image_counts_once(self):
        a, b = ValueTable(self.embeds, top_k=2), ValueTable(self.embeds, top_k=2)
        a.update([4, 4, 9, 1], [0.8, 0.8, 0.5, 0.1])
        b.update([4, 9, 1], [0.8, 0.5, 0.1])
        np.testing.assert_allclose(a.scores, b.scores)

    def test_best_image_and_its_neighbor_gain_most(self):
        embeds = np.concatenate([self.embeds, self.embeds[:1] + 0.01])
        table = ValueTable(embeds, top_k=1)
        table.update([0, 1, 2], [0.9, 0.2, 0.1])
        self.assertEqual(table.best(2), [0, 30])

    def test_extend_adds_images_with_the_initial_score(self):
        table = ValueTable(self.embeds)
        table.update([0, 1], [0.9, 0.2])
        self.assertEqual(table.extend(self.embeds[:2] * 2), [30, 31])
        np.testing.assert_allclose(table.scores[30:], 1 / 30)
        table.update([30, 31], [0.9, 0.2])
        self.assertAlmostEqual(table.probabilities().sum(), 1)

    def test_sampling_keeps_to_the_candidates(self):
        table = ValueTable(self.embeds)
        drawn = table.sample(5, candidates=[3, 7, 11, 19, 23, 29], rng=np.random.default_rng(0))
        self.assertEqual(len(set(drawn)), 5)
        self.assertLessEqual(set(drawn), {3, 7, 11, 19, 23, 29})
        self.assertEqual(sorted(table.sample(9, candidates=[1, 2])), [1, 2])

    def test_standardized_scores_sharpen_the_distribution(self):
        flat, sharp = ValueTable(self.embeds, standardize=False), ValueTable(self.embeds)
        np.testing.assert_allclose(sharp.probabilities(), 1 / 30)
        for table in (flat, sharp):
            table.update([0, 1, 2], [0.9, 0.2, 0.1])
        self.assertGreater(sharp.probabilities().max(), flat.probabilities().max())


if __name__ == "__main__":
    unittest.main()
