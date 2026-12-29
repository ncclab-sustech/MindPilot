import sys
from pathlib import Path

import numpy as np
import pytest


SYNTH_DIR = Path(__file__).resolve().parents[1] / 'synthesizing_eeg_data'
sys.path.insert(0, str(SYNTH_DIR))

from encoding_config import (  # noqa: E402
	align_eeg_times_to_tensor,
	time_window_indices_from_times,
)


def test_public_300_metadata_points_align_to_250_tensor_points():
	metadata = np.arange(-0.2, 1.0, 0.004)
	aligned = align_eeg_times_to_tensor(metadata, 250)
	assert aligned.shape == (250,)
	assert aligned[0] == pytest.approx(0.0)
	assert aligned[-1] == pytest.approx(0.996)


def test_only_confirmed_300_to_250_mismatch_is_allowed():
	with pytest.raises(ValueError, match='only 300->250'):
		align_eeg_times_to_tensor(np.arange(299) * 0.004, 250)


def test_corrected_window_is_indices_15_through_125_and_111_points():
	times = np.arange(250) * 0.004
	indices, times_ms = time_window_indices_from_times(times, 60, 500)
	assert np.array_equal(indices, np.arange(15, 126))
	assert len(indices) == 111
	assert times_ms[[0, -1]] == pytest.approx([60.0, 500.0])


def test_legacy_slice_really_means_256_through_704_ms():
	times_ms = np.arange(250) * 4
	legacy = times_ms[64:177]
	assert len(legacy) == 113
	assert legacy[[0, -1]].tolist() == [256, 704]
