import sys
import unittest
from pathlib import Path

import numpy as np


ENCODING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENCODING_DIR))

from table1_reproduction.metrics import (  # noqa: E402
	CORRECTED_SLICE,
	LEGACY_SLICE,
	N_SPLITS,
	aggregate_window,
	fixed_split_indices,
)


class Table1MetricsTest(unittest.TestCase):
	def test_fixed_splits_are_complementary_deterministic_40_trial_halves(self):
		first = fixed_split_indices()
		second = fixed_split_indices()
		assert len(first) == N_SPLITS
		assert all(len(indices) == 40 and len(np.unique(indices)) == 40 for indices in first)
		assert all(np.array_equal(a, b) for a, b in zip(first, second))

	def test_aggregate_window_widths_are_explicit(self):
		values = np.ones((100, 17, 250))
		assert aggregate_window(values, CORRECTED_SLICE) == 1.0
		assert aggregate_window(values, LEGACY_SLICE) == 1.0


if __name__ == '__main__':
	unittest.main()
