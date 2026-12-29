#!/usr/bin/env python3
"""Compute the corrected and legacy-audit THINGS-EEG2 noise ceilings."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ENCODING_DIR = Path(__file__).resolve().parents[1]
SYNTH_DIR = ENCODING_DIR / 'synthesizing_eeg_data'
if str(SYNTH_DIR) not in sys.path:
	sys.path.insert(0, str(SYNTH_DIR))
if str(ENCODING_DIR) not in sys.path:
	sys.path.insert(0, str(ENCODING_DIR))

from encoding_config import (  # noqa: E402
	BRAIN_REGIONS,
	align_eeg_times_to_tensor,
	load_npy_dict,
	time_window_indices_from_times,
)
from table1_reproduction.metrics import (  # noqa: E402
	LEGACY_SLICE,
	N_SPLITS,
	SEED,
	aggregate_window,
	split_half_metrics,
)


EXPECTED_PERCENT = {
	'legacy_lower_mean': 18.18002044,
	'legacy_lower_sd': 4.38905459,
	'corrected_lower_mean': 38.75065166,
	'corrected_lower_sd': 6.25866181,
	'corrected_upper_mean': 82.89102356,
	'corrected_upper_sd': 1.90303923,
}


def _git_commit(repo: Path) -> str:
	try:
		return subprocess.check_output(
			['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
	except (OSError, subprocess.CalledProcessError):
		return 'unknown'


def load_subject_test(path: Path) -> tuple[np.ndarray, np.ndarray]:
	data = load_npy_dict(path)
	raw = data['preprocessed_eeg_data']
	if raw.shape != (200, 80, 63, 250):
		raise ValueError(f'Unexpected public test EEG shape in {path}: {raw.shape}')
	channel_names = list(data['ch_names'])
	selected = BRAIN_REGIONS['posterior_canonical']
	missing = [channel for channel in selected if channel not in channel_names]
	if missing:
		raise ValueError(f'Missing posterior channels in {path}: {missing}')
	indices = [channel_names.index(channel) for channel in selected]
	times = align_eeg_times_to_tensor(data['times'], raw.shape[-1])
	return raw[:, :, indices, :], times


def compute_subject(subject: int, eeg_data_dir: Path) -> dict[str, float | int]:
	path = eeg_data_dir / f'sub-{subject:02d}' / 'preprocessed_eeg_test.npy'
	y_test, times = load_subject_test(path)
	corrected_indices, corrected_ms = time_window_indices_from_times(times, 60, 500)
	if not np.array_equal(corrected_indices, np.arange(15, 126)):
		raise AssertionError(f'Corrected indices changed: {corrected_indices}')
	metrics = split_half_metrics(y_test, seed=SEED, n_splits=N_SPLITS)
	row = {
		'subject': subject,
		'legacy_lower': aggregate_window(metrics['noise_ceiling_low'], LEGACY_SLICE),
		'corrected_lower': float(np.mean(
			metrics['noise_ceiling_low'][:, :, corrected_indices])),
		'corrected_upper': float(np.mean(
			metrics['noise_ceiling_up'][:, :, corrected_indices])),
		'corrected_start_ms': float(corrected_ms[0]),
		'corrected_end_ms': float(corrected_ms[-1]),
		'corrected_n_times': int(len(corrected_indices)),
		'legacy_start_ms': 256.0,
		'legacy_end_ms': 704.0,
		'legacy_n_times': LEGACY_SLICE.stop - LEGACY_SLICE.start,
	}
	return row


def summarize(rows: list[dict[str, float | int]]) -> dict[str, dict[str, float]]:
	result = {}
	for name in ('legacy_lower', 'corrected_lower', 'corrected_upper'):
		values = np.asarray([row[name] for row in rows], dtype=float)
		result[name] = {
			'mean': float(np.mean(values)),
			'sample_sd': float(np.std(values, ddof=1)),
			'mean_percent': float(np.mean(values) * 100),
			'sample_sd_percent': float(np.std(values, ddof=1) * 100),
		}
	return result


def enforce_regression(summary: dict[str, dict[str, float]]) -> None:
	actual = {
		'legacy_lower_mean': summary['legacy_lower']['mean_percent'],
		'legacy_lower_sd': summary['legacy_lower']['sample_sd_percent'],
		'corrected_lower_mean': summary['corrected_lower']['mean_percent'],
		'corrected_lower_sd': summary['corrected_lower']['sample_sd_percent'],
		'corrected_upper_mean': summary['corrected_upper']['mean_percent'],
		'corrected_upper_sd': summary['corrected_upper']['sample_sd_percent'],
	}
	for key, expected in EXPECTED_PERCENT.items():
		if not np.isclose(actual[key], expected, atol=5e-7, rtol=0):
			raise AssertionError(f'{key}: expected {expected:.8f}, got {actual[key]:.8f}')


def write_outputs(
		rows: list[dict[str, float | int]],
		summary: dict[str, dict[str, float]],
		output_dir: Path,
		eeg_data_dir: Path) -> None:
	output_dir.mkdir(parents=True, exist_ok=True)
	fieldnames = list(rows[0])
	with (output_dir / 'noise_ceiling_per_subject.csv').open('w', newline='') as handle:
		writer = csv.DictWriter(handle, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)

	payload = {
		'created_utc': datetime.now(timezone.utc).isoformat(),
		'git_commit': _git_commit(ENCODING_DIR.parent),
		'eeg_data_dir': str(eeg_data_dir.resolve()),
		'subjects': list(range(1, 11)),
		'seed_reset_per_subject': SEED,
		'n_splits': N_SPLITS,
		'n_test_repetitions': 80,
		'repetitions_per_half': 40,
		'n_test_conditions': 200,
		'channels': BRAIN_REGIONS['posterior_canonical'],
		'corrected_window': {
			'milliseconds_inclusive': [60, 500],
			'tensor_indices_inclusive': [15, 125],
			'n_timepoints': 111,
		},
		'legacy_audit_window': {
			'milliseconds_inclusive': [256, 704],
			'tensor_indices_inclusive': [64, 176],
			'n_timepoints': 113,
		},
		'per_subject': rows,
		'group_summary': summary,
	}
	with (output_dir / 'noise_ceiling_summary.json').open('w') as handle:
		json.dump(payload, handle, indent=2)

	with (output_dir / 'noise_ceiling_group_summary.csv').open('w', newline='') as handle:
		writer = csv.writer(handle)
		writer.writerow(['metric', 'mean', 'sample_sd', 'mean_percent', 'sample_sd_percent'])
		for name, values in summary.items():
			writer.writerow([
				name,
				f'{values["mean"]:.10f}',
				f'{values["sample_sd"]:.10f}',
				f'{values["mean_percent"]:.8f}',
				f'{values["sample_sd_percent"]:.8f}',
			])


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument('--eeg_data_dir', required=True, type=Path)
	parser.add_argument(
		'--output_dir',
		default=ENCODING_DIR / 'table1_reproduction' / 'reports',
		type=Path,
	)
	parser.add_argument('--enforce_regression', action='store_true')
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	rows = []
	for subject in range(1, 11):
		row = compute_subject(subject, args.eeg_data_dir)
		rows.append(row)
		print(
			f'sub-{subject:02d}: legacy={row["legacy_lower"] * 100:.8f}% '
			f'corrected-low={row["corrected_lower"] * 100:.8f}% '
			f'corrected-up={row["corrected_upper"] * 100:.8f}%',
			flush=True,
		)
	summary = summarize(rows)
	if args.enforce_regression:
		enforce_regression(summary)
	write_outputs(rows, summary, args.output_dir, args.eeg_data_dir)
	for name, values in summary.items():
		print(
			f'{name}: {values["mean_percent"]:.8f} '
			f'+/- {values["sample_sd_percent"]:.8f}%',
		)


if __name__ == '__main__':
	main()
