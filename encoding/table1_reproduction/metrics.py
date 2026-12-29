"""Gifford split-half metrics used by the Table 1 reproduction."""

from __future__ import annotations

import numpy as np
from sklearn.utils import resample


SEED = 20200220
N_SPLITS = 100
N_TEST_CONDITIONS = 200
N_TEST_REPETITIONS = 80
N_POSTERIOR_CHANNELS = 17
N_FULL_TIMES = 250
CORRECTED_SLICE = slice(15, 126)  # 60--500 ms, inclusive: 111 samples.
LEGACY_SLICE = slice(64, 177)  # Audit only: 256--704 ms, inclusive.


def _pearson_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
	"""Pearson r over axis 0, independently for all channel/time columns."""
	x = np.asarray(x, dtype=np.float64)
	y = np.asarray(y, dtype=np.float64)
	x_centered = x - np.mean(x, axis=0, keepdims=True)
	y_centered = y - np.mean(y, axis=0, keepdims=True)
	numerator = np.sum(x_centered * y_centered, axis=0)
	denominator = np.sqrt(
		np.sum(x_centered * x_centered, axis=0)
		* np.sum(y_centered * y_centered, axis=0))
	with np.errstate(divide='ignore', invalid='ignore'):
		return numerator / denominator


def validate_biological_test_eeg(y_test: np.ndarray) -> None:
	expected = (
		N_TEST_CONDITIONS,
		N_TEST_REPETITIONS,
		N_POSTERIOR_CHANNELS,
		N_FULL_TIMES,
	)
	if y_test.shape != expected:
		raise ValueError(f'Expected biological EEG shape {expected}, got {y_test.shape}')
	if not np.isfinite(y_test).all():
		raise ValueError('Biological EEG contains non-finite values')


def validate_synthetic_test_eeg(y_pred: np.ndarray) -> None:
	expected = (N_TEST_CONDITIONS, N_POSTERIOR_CHANNELS, N_FULL_TIMES)
	if y_pred.shape != expected:
		raise ValueError(f'Expected synthetic EEG shape {expected}, got {y_pred.shape}')
	if not np.isfinite(y_pred).all():
		raise ValueError('Synthetic EEG contains non-finite values')


def fixed_split_indices(
		n_repetitions: int = N_TEST_REPETITIONS,
		n_splits: int = N_SPLITS,
		seed: int = SEED) -> list[np.ndarray]:
	"""Reproduce Gifford's sklearn-resample 40/40 splits.

	This function resets NumPy's legacy global RNG for every subject, matching
	the original script and the stated independent per-subject seed protocol.
	"""
	if n_repetitions != N_TEST_REPETITIONS:
		raise ValueError(f'Expected 80 test repetitions, got {n_repetitions}')
	np.random.seed(seed)
	return [
		resample(
			np.arange(n_repetitions),
			replace=False,
			n_samples=n_repetitions // 2,
		)
		for _ in range(n_splits)
	]


def split_half_metrics(
		y_test: np.ndarray,
		y_pred: np.ndarray | None = None,
		*,
		seed: int = SEED,
		n_splits: int = N_SPLITS,
) -> dict[str, np.ndarray]:
	"""Compute full 250-point low/up ceilings and optional model performance."""
	validate_biological_test_eeg(y_test)
	if y_pred is not None:
		validate_synthetic_test_eeg(y_pred)

	splits = fixed_split_indices(y_test.shape[1], n_splits, seed)
	all_average = np.mean(y_test, axis=1)
	lower = np.empty((n_splits, N_POSTERIOR_CHANNELS, N_FULL_TIMES))
	upper = np.empty_like(lower)
	performance = np.empty_like(lower) if y_pred is not None else None
	all_indices = np.arange(N_TEST_REPETITIONS)

	for split_no, selected in enumerate(splits):
		remaining = np.delete(all_indices, selected)
		half_selected = np.mean(y_test[:, selected, :, :], axis=1)
		half_remaining = np.mean(y_test[:, remaining, :, :], axis=1)
		lower[split_no] = _pearson_columns(half_selected, half_remaining)
		upper[split_no] = _pearson_columns(all_average, half_remaining)
		if performance is not None:
			performance[split_no] = _pearson_columns(y_pred, half_remaining)

	result = {'noise_ceiling_low': lower, 'noise_ceiling_up': upper}
	if performance is not None:
		result['model_performance'] = performance
	return result


def model_split_performance(
		y_test: np.ndarray,
		y_pred: np.ndarray,
		*,
		seed: int = SEED,
		n_splits: int = N_SPLITS,
) -> np.ndarray:
	"""Compute only model-vs-half correlations for a fixed synthetic EEG.

	Noise ceilings do not depend on the model and are computed once per subject
	by the caller. Keeping this path separate avoids recomputing both ceiling
	bounds for every DNN while preserving the identical 40-trial splits.
	"""
	validate_biological_test_eeg(y_test)
	validate_synthetic_test_eeg(y_pred)
	splits = fixed_split_indices(y_test.shape[1], n_splits, seed)
	performance = np.empty((n_splits, N_POSTERIOR_CHANNELS, N_FULL_TIMES))
	all_indices = np.arange(N_TEST_REPETITIONS)
	for split_no, selected in enumerate(splits):
		remaining = np.delete(all_indices, selected)
		half_remaining = np.mean(y_test[:, remaining, :, :], axis=1)
		performance[split_no] = _pearson_columns(y_pred, half_remaining)
	return performance


def aggregate_window(values: np.ndarray, window: slice) -> float:
	"""Average over splits, 17 channels, and an explicit tensor-time slice."""
	windowed = values[:, :, window]
	if windowed.shape[2] not in (111, 113):
		raise ValueError(f'Unexpected audit window width: {windowed.shape[2]}')
	return float(np.mean(windowed))
