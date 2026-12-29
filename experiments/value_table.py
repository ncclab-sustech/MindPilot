"""Score table of the closed loop, shared by interactive search and heuristic generation.

Implements Eqs. (1)-(3) of the paper (Algorithms 1 and 2). For the images evaluated in one round, with
I_best the top_k of them by reward r, and s the cosine similarity of CLIP embeddings:

    S'_i    = (1 - alpha) * S_i + alpha * r_i          for i in I_best, S'_i = S_i otherwise     Eq. (1)
    S_new_j = (1 - beta) * S'_j
              + beta / |I_best| * sum_{i in I_best} S'_i * softmax_l( s(u_i, u_l) )_j             Eq. (2)
    P_j     = softmax( S_new / SD(S_new) )_j                                                      Eq. (3)

Version 3 of the paper has no SD in Eq. (3). The standard deviation is taken over the images that can be drawn.
"""

import numpy as np


def softmax(x):
    x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


class ValueTable:
    """One score per image of the database. Generated images are appended with extend()."""

    def __init__(self, embeds, alpha=0.1, beta=0.1, top_k=4, standardize=True):
        """
        embeds: CLIP embeddings of the database images, one row per image.
        standardize: divide the scores by their standard deviation before the softmax, as in Eq. (3). The scores
            start at 1 / N and differ by much less than 1, so without it (False) the probabilities stay close to
            uniform and the search is no better than random sampling.
        """
        embeds = self._as_array(embeds)
        self.alpha, self.beta, self.top_k, self.standardize = alpha, beta, top_k, standardize
        self.initial_score = 1 / len(embeds)
        self.unit = np.empty((0, embeds.shape[1]))
        self.scores = np.empty(0)
        self.extend(embeds)

    @staticmethod
    def _as_array(embeds):
        if hasattr(embeds, "detach"):  # torch tensor
            embeds = embeds.detach().float().cpu().numpy()
        return np.asarray(embeds, dtype=np.float64)

    def __len__(self):
        return len(self.scores)

    def extend(self, embeds):
        """Add new images with the initial score 1 / N and return their indices."""
        embeds = self._as_array(embeds)
        first = len(self)
        self.unit = np.concatenate([self.unit, embeds / np.linalg.norm(embeds, axis=1, keepdims=True)])
        self.scores = np.concatenate([self.scores, np.full(len(embeds), self.initial_score)])
        return list(range(first, len(self)))

    def update(self, indices, rewards):
        """Eqs. (1) and (2) for the images evaluated in one round. An index may occur more than once."""
        reward = {}
        for i, r in zip(indices, rewards, strict=True):
            reward[int(i)] = max(float(r), reward.get(int(i), -np.inf))
        best = sorted(reward, key=reward.get, reverse=True)[:self.top_k]

        scores = self.scores.copy()
        scores[best] = (1 - self.alpha) * scores[best] + self.alpha * np.array([reward[i] for i in best])
        spread = scores[best] @ softmax(self.unit[best] @ self.unit.T)
        self.scores = (1 - self.beta) * scores + self.beta / len(best) * spread

    def probabilities(self, candidates=None):
        """Eq. (3), over all images or over the given candidates only."""
        scores = self.scores if candidates is None else self.scores[np.asarray(candidates)]
        spread = scores.std()
        # Equal scores: rounding errors must not be amplified
        if self.standardize and spread > 1e-12 * np.abs(scores).max():
            scores = scores / spread
        return softmax(scores)

    def sample(self, size, candidates=None, rng=np.random):
        """Roulette-wheel selection without replacement. Returns image indices."""
        candidates = np.arange(len(self)) if candidates is None else np.asarray(candidates)
        size = min(size, len(candidates))
        return [int(i) for i in rng.choice(candidates, size=size, replace=False, p=self.probabilities(candidates))]

    def best(self, size=1):
        """Indices of the images with the highest scores, best first."""
        return [int(i) for i in np.argsort(-self.scores, kind="stable")[:size]]
