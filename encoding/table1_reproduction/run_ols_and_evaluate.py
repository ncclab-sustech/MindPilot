#!/usr/bin/env python3
"""Fit within-subject OLS and evaluate one complete Table 1 feature track."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ENCODING_DIR = Path(__file__).resolve().parents[1]
SYNTH_DIR = ENCODING_DIR / 'synthesizing_eeg_data'
sys.path[:0] = [str(SYNTH_DIR), str(ENCODING_DIR)]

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
	model_split_performance,
	split_half_metrics,
)


MODELS = (
	'alexnet', 'resnet50', 'cornet_s', 'moco', 'vit_b_32',
	'openclip_vit_b_32', 'dino_vit_b_16', 'dino2_vit_b_14',
	'synclr_vit_b_16',
)
CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open('rb') as handle:
		for chunk in iter(lambda: handle.read(CHUNK_SIZE), b''):
			digest.update(chunk)
	return digest.hexdigest()


def git_commit() -> str:
	return subprocess.check_output(
		['git', 'rev-parse', 'HEAD'], cwd=ENCODING_DIR.parent, text=True).strip()


def pca_paths(feature_root: Path, model: str) -> tuple[Path, Path]:
	directory = (
		feature_root / f'dnn_feature_maps_{model}' / 'pca_feature_maps' /
		model / 'pretrained-True' / 'layers-all')
	return (
		directory / 'pca_feature_maps_training.npy',
		directory / 'pca_feature_maps_test.npy',
	)


def load_pca(feature_root: Path, model: str) -> tuple[np.ndarray, np.ndarray, dict]:
	train_path, test_path = pca_paths(feature_root, model)
	train_dict = np.load(train_path, allow_pickle=True).item()
	test_dict = np.load(test_path, allow_pickle=True).item()
	if list(train_dict) != ['all_layers'] or list(test_dict) != ['all_layers']:
		raise ValueError(f'{model}: layers-all PCA files must contain only all_layers')
	train = np.asarray(train_dict['all_layers'])
	test = np.asarray(test_dict['all_layers'])
	if train.shape[0] != 16540 or test.shape[0] != 200:
		raise ValueError(f'{model}: PCA rows must be 16540/200, got {train.shape}/{test.shape}')
	if train.shape[1] < 3000 or test.shape[1] < 3000:
		raise ValueError(f'{model}: PCA files must save at least 3000 columns')
	if not np.isfinite(train).all() or not np.isfinite(test).all():
		raise ValueError(f'{model}: PCA features contain non-finite values')
	identity = {
		'training_path': str(train_path.resolve()),
		'training_sha256': sha256_file(train_path),
		'test_path': str(test_path.resolve()),
		'test_sha256': sha256_file(test_path),
		'training_shape': list(train.shape),
		'test_shape': list(test.shape),
	}
	return train[:, :1000], test[:, :1000], identity


def selected_indices(channel_names: list[str]) -> list[int]:
	channels = BRAIN_REGIONS['posterior_canonical']
	missing = [channel for channel in channels if channel not in channel_names]
	if missing:
		raise ValueError(f'Missing posterior channels: {missing}')
	return [channel_names.index(channel) for channel in channels]


def load_subject_training(path: Path) -> tuple[np.ndarray, np.ndarray]:
	data = load_npy_dict(path)
	raw = data['preprocessed_eeg_data']
	if raw.shape != (16540, 4, 63, 250):
		raise ValueError(f'Unexpected training EEG shape: {raw.shape}')
	indices = selected_indices(list(data['ch_names']))
	times = align_eeg_times_to_tensor(data['times'], raw.shape[-1])
	# Four training repetitions are averaged before the within-subject OLS fit.
	y = np.mean(raw[:, :, indices, :], axis=1, dtype=np.float64)
	return y, times


def load_subject_test(path: Path) -> tuple[np.ndarray, np.ndarray]:
	data = load_npy_dict(path)
	raw = data['preprocessed_eeg_data']
	if raw.shape != (200, 80, 63, 250):
		raise ValueError(f'Unexpected test EEG shape: {raw.shape}')
	indices = selected_indices(list(data['ch_names']))
	times = align_eeg_times_to_tensor(data['times'], raw.shape[-1])
	return raw[:, :, indices, :], times


def fit_predict_ols(x_train: np.ndarray, x_test: np.ndarray, y_train: np.ndarray) -> np.ndarray:
	"""Match the paper code's float32 intercept + normal-equation OLS."""
	x_train = np.asarray(x_train, dtype=np.float32)
	x_test = np.asarray(x_test, dtype=np.float32)
	y_flat = np.asarray(y_train.reshape(y_train.shape[0], -1), dtype=np.float32)
	ones_train = np.ones((x_train.shape[0], 1), dtype=np.float32)
	ones_test = np.ones((x_test.shape[0], 1), dtype=np.float32)
	x_train = torch.from_numpy(np.concatenate([ones_train, x_train], axis=1))
	x_test = torch.from_numpy(np.concatenate([ones_test, x_test], axis=1))
	y_flat = torch.from_numpy(y_flat)
	gram = x_train.T @ x_train
	rhs = x_train.T @ y_flat
	coefficients = torch.linalg.solve(gram, rhs)
	prediction = (x_test @ coefficients).numpy()
	return prediction.reshape(200, 17, 250)


def save_synthetic(
		path: Path,
		prediction: np.ndarray,
		times: np.ndarray,
		model: str,
		track: str,
		feature_identity: dict) -> str:
	if prediction.shape != (200, 17, 250) or not np.isfinite(prediction).all():
		raise ValueError(f'Invalid synthetic EEG for {model}: {prediction.shape}')
	path.parent.mkdir(parents=True, exist_ok=True)
	np.save(path, {
		'synthetic_data': {'all_layers': prediction},
		'ch_names': BRAIN_REGIONS['posterior_canonical'],
		'times': times,
		'model': model,
		'track': track,
		'feature_identity': feature_identity,
	})
	return sha256_file(path)


def evaluate(
		prediction: np.ndarray,
		y_test: np.ndarray,
		times: np.ndarray,
		noise_metrics: dict[str, np.ndarray]) -> dict[str, float | int]:
	corrected_indices, corrected_ms = time_window_indices_from_times(times, 60, 500)
	if not np.array_equal(corrected_indices, np.arange(15, 126)):
		raise AssertionError('Corrected window must be tensor indices 15--125')
	performance = model_split_performance(
		y_test, prediction, seed=SEED, n_splits=N_SPLITS)
	return {
		'legacy_performance': aggregate_window(performance, LEGACY_SLICE),
		'corrected_performance': float(np.mean(
			performance[:, :, corrected_indices])),
		'corrected_noise_ceiling_low': float(np.mean(
			noise_metrics['noise_ceiling_low'][:, :, corrected_indices])),
		'corrected_noise_ceiling_up': float(np.mean(
			noise_metrics['noise_ceiling_up'][:, :, corrected_indices])),
		'corrected_n_times': int(len(corrected_indices)),
		'corrected_start_ms': float(corrected_ms[0]),
		'corrected_end_ms': float(corrected_ms[-1]),
	}


def summarize(rows: list[dict]) -> list[dict]:
	group = []
	for model in sorted({row['model'] for row in rows}, key=MODELS.index):
		model_rows = [row for row in rows if row['model'] == model]
		entry = {'track': model_rows[0]['track'], 'model': model, 'n_subjects': len(model_rows)}
		for metric in (
				'legacy_performance', 'corrected_performance',
				'corrected_noise_ceiling_low', 'corrected_noise_ceiling_up'):
			values = np.asarray([row[metric] for row in model_rows])
			entry[f'{metric}_mean'] = float(values.mean())
			entry[f'{metric}_sample_sd'] = float(values.std(ddof=1))
		entry['legacy_reproduction_status'] = (
			'not_claimed_strict_without_matching_historical_feature_hash')
		group.append(entry)
	return group


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument('--track', required=True)
	parser.add_argument('--feature_root', required=True, type=Path)
	parser.add_argument('--eeg_data_dir', required=True, type=Path)
	parser.add_argument('--output_dir', required=True, type=Path)
	parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
	parser.add_argument('--reuse_synthetic', action='store_true')
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	args.output_dir.mkdir(parents=True, exist_ok=True)
	features = {}
	for model in args.models:
		features[model] = load_pca(args.feature_root, model)

	rows = []
	for subject in range(1, 11):
		subject_dir = args.eeg_data_dir / f'sub-{subject:02d}'
		y_train, train_times = load_subject_training(
			subject_dir / 'preprocessed_eeg_training.npy')
		y_test, test_times = load_subject_test(
			subject_dir / 'preprocessed_eeg_test.npy')
		if not np.array_equal(train_times, test_times):
			raise ValueError('Training/test time axes differ after independent alignment')
		# The two ceiling bounds are subject properties, not model properties.
		# Compute them once, then reuse the exact fixed splits for every DNN.
		noise_metrics = split_half_metrics(y_test, seed=SEED, n_splits=N_SPLITS)

		for model in args.models:
			x_train, x_test, feature_identity = features[model]
			synthetic_path = (
				args.output_dir / 'synthetic' / model /
				f'sub-{subject:02d}' / 'synthetic_eeg_test.npy')
			if args.reuse_synthetic and synthetic_path.exists():
				payload = np.load(synthetic_path, allow_pickle=True).item()
				prediction = payload['synthetic_data']['all_layers']
				synthetic_sha = sha256_file(synthetic_path)
			else:
				prediction = fit_predict_ols(x_train, x_test, y_train)
				synthetic_sha = save_synthetic(
					synthetic_path, prediction, train_times, model, args.track,
					feature_identity)
			metrics = evaluate(prediction, y_test, test_times, noise_metrics)
			row = {
				'track': args.track,
				'subject': subject,
				'model': model,
				'synthetic_sha256': synthetic_sha,
				'feature_training_sha256': feature_identity['training_sha256'],
				'feature_test_sha256': feature_identity['test_sha256'],
				**metrics,
			}
			rows.append(row)
			print(
				f'{args.track} sub-{subject:02d} {model}: '
				f'legacy={metrics["legacy_performance"]:.6f}, '
				f'corrected={metrics["corrected_performance"]:.6f}',
				flush=True,
			)

	group = summarize(rows)
	with (args.output_dir / 'per_subject_model.csv').open('w', newline='') as handle:
		writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)
	with (args.output_dir / 'group_summary.csv').open('w', newline='') as handle:
		writer = csv.DictWriter(handle, fieldnames=list(group[0]))
		writer.writeheader()
		writer.writerows(group)
	with (args.output_dir / 'summary.json').open('w') as handle:
		json.dump({
			'created_utc': datetime.now(timezone.utc).isoformat(),
			'git_commit': git_commit(),
			'track': args.track,
			'seed_reset_per_subject': SEED,
			'n_splits': N_SPLITS,
			'corrected_window_ms_inclusive': [60, 500],
			'legacy_audit_window_ms_inclusive': [256, 704],
			'group_summary': group,
			'per_subject': rows,
		}, handle, indent=2)


if __name__ == '__main__':
	main()
