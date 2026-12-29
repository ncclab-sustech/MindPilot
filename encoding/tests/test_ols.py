"""Regression tests for the memory-efficient multivariate OLS implementation."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(
    Path(__file__).resolve().parents[1] / "synthesizing_eeg_data"))
from ols import OLS_pytorch  # noqa: E402


class MultivariateOlsTest(unittest.TestCase):
    def test_matches_numpy_lstsq_for_transposed_targets(self):
        rng = np.random.RandomState(7)
        x = rng.randn(40, 5).astype(np.float32)
        y = rng.randn(40, 8).astype(np.float32)
        model = OLS_pytorch(use_gpu=False)
        returned = model.fit(x, y.T)
        predicted = model.predict(x)
        expected_coef = np.linalg.lstsq(
            np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
        np.testing.assert_allclose(returned.T, expected_coef, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(
            predicted, np.column_stack((np.ones(len(x)), x)) @ expected_coef,
            rtol=2e-5, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
