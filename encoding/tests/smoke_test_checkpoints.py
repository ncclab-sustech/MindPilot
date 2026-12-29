#!/usr/bin/env python3
"""One-image checkpoint/layer/shape/finite/determinism smoke tests for all DNNs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTION_DIR = REPO_ROOT / 'encoding' / 'dnn_feature_maps_extraction'
sys.path.insert(0, str(EXTRACTION_DIR))

from extract_feature_maps import (  # noqa: E402
	SUPPORTED_DNNS,
	build_extractor,
	checkpoint_path,
)


EXPECTED_LAYERS = {
	'alexnet': ['maxpool1', 'maxpool2', 'ReLU3', 'ReLU4', 'maxpool5', 'ReLU6', 'ReLU7', 'fc8'],
	'resnet50': ['block1', 'block2', 'block3', 'block4', 'fc'],
	'cornet_s': ['V1', 'V2', 'V4', 'IT', 'decoder'],
	'moco': ['block1', 'block2', 'block3', 'block4', 'fc'],
	'vit_b_32': ['encoder.layer.3', 'encoder.layer.6', 'encoder.layer.9', 'encoder.layer.11'],
	'openclip_vit_b_32': [
		'visual.transformer.resblocks.3', 'visual.transformer.resblocks.6',
		'visual.transformer.resblocks.9', 'visual.transformer.resblocks.11'],
	'dino_vit_b_16': ['blocks.3', 'blocks.6', 'blocks.9', 'blocks.11'],
	'dino2_vit_b_14': ['blocks.3', 'blocks.6', 'blocks.9', 'blocks.11'],
	'synclr_vit_b_16': ['blocks.3', 'blocks.6', 'blocks.9', 'blocks.11'],
}


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open('rb') as handle:
		for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
			digest.update(chunk)
	return digest.hexdigest()


def locked_hashes(manifest_path: Path) -> dict[str, set[str]]:
	with manifest_path.open() as handle:
		manifest = json.load(handle)
	if manifest['model_count'] != 9:
		raise ValueError('Weight manifest must lock nine models')
	result = {}
	for asset in manifest['assets']:
		result.setdefault(asset['model'], set()).add(asset['sha256'])
	return result


def run_one(model_name: str, image: Image.Image, hashes: dict[str, set[str]]) -> dict:
	checkpoint = Path(checkpoint_path(model_name))
	checkpoint_sha = sha256_file(checkpoint)
	if checkpoint_sha not in hashes[model_name]:
		raise AssertionError(f'{model_name}: checkpoint SHA256 is absent from asset manifest')
	args = SimpleNamespace(
		dnn=model_name,
		pretrained=True,
		layer='all',
		dino_repo='',
		dinov2_repo='',
	)
	model, preprocess = build_extractor(args)
	model.eval()
	if list(model.feat_list) != EXPECTED_LAYERS[model_name]:
		raise AssertionError(
			f'{model_name}: expected {EXPECTED_LAYERS[model_name]}, got {model.feat_list}')
	input_tensor = preprocess(image)
	with torch.no_grad():
		first = model(input_tensor)
		second = model(input_tensor)
	if len(first) != len(EXPECTED_LAYERS[model_name]):
		raise AssertionError(f'{model_name}: missing layer outputs')
	shapes = {}
	for layer, a, b in zip(model.feat_list, first, second):
		array_a = a.detach().cpu().numpy()
		array_b = b.detach().cpu().numpy()
		if array_a.size == 0 or not np.isfinite(array_a).all():
			raise AssertionError(f'{model_name}/{layer}: empty or non-finite output')
		if not np.array_equal(array_a, array_b):
			raise AssertionError(f'{model_name}/{layer}: non-deterministic CPU output')
		shapes[layer] = list(array_a.shape)
	return {
		'model': model_name,
		'checkpoint': str(checkpoint.resolve()),
		'checkpoint_sha256': checkpoint_sha,
		'layers': list(model.feat_list),
		'output_shapes': shapes,
		'finite': True,
		'deterministic': True,
	}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument('--image', required=True, type=Path)
	parser.add_argument(
		'--manifest',
		default=REPO_ROOT / 'encoding' / 'pretrain_weights' / 'assets_manifest.json',
		type=Path,
	)
	parser.add_argument(
		'--output',
		default=REPO_ROOT / 'encoding' / 'table1_reproduction' / 'reports' /
		'smoke_test_report.json',
		type=Path,
	)
	parser.add_argument('--models', nargs='+', choices=SUPPORTED_DNNS, default=list(SUPPORTED_DNNS))
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	hashes = locked_hashes(args.manifest)
	image = Image.open(args.image).convert('RGB')
	rows = []
	for model_name in args.models:
		print(f'[smoke] {model_name}', flush=True)
		rows.append(run_one(model_name, image, hashes))
		gc.collect()
	args.output.parent.mkdir(parents=True, exist_ok=True)
	with args.output.open('w') as handle:
		json.dump({
			'created_utc': datetime.now(timezone.utc).isoformat(),
			'image': str(args.image.resolve()),
			'model_count': len(rows),
			'results': rows,
		}, handle, indent=2)
	print(f'Wrote smoke report: {args.output}')


if __name__ == '__main__':
	main()
