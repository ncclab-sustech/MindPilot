#!/usr/bin/env python3
"""Resume, verify, and inventory the nine Table 1 visual checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_CATALOG = SCRIPT_DIR / 'weight_sources.json'
DEFAULT_MANIFEST = SCRIPT_DIR / 'assets_manifest.json'
CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open('rb') as handle:
		for chunk in iter(lambda: handle.read(CHUNK_SIZE), b''):
			digest.update(chunk)
	return digest.hexdigest()


def load_json(path: Path, default):
	if not path.exists():
		return default
	with path.open() as handle:
		return json.load(handle)


def prior_lock(manifest: dict, relative_path: str) -> dict:
	for asset in manifest.get('assets', []):
		if asset.get('relative_path') == relative_path:
			return asset
	return {}


def expected_identity(file_spec: dict, prior: dict) -> tuple[int | None, str | None]:
	size = file_spec.get('size_bytes') or prior.get('size_bytes')
	digest = file_spec.get('sha256') or prior.get('sha256')
	return size, digest


def verify(path: Path, expected_size: int | None, expected_sha: str | None) -> dict:
	if not path.is_file():
		raise FileNotFoundError(path)
	size = path.stat().st_size
	if expected_size is not None and size != expected_size:
		raise ValueError(f'{path}: expected {expected_size} bytes, got {size}')
	digest = sha256_file(path)
	if expected_sha is not None and digest.lower() != expected_sha.lower():
		raise ValueError(f'{path}: expected SHA256 {expected_sha}, got {digest}')
	return {'size_bytes': size, 'sha256': digest}


def _content_total(response, offset: int) -> int | None:
	content_range = response.headers.get('Content-Range')
	if content_range and '/' in content_range:
		return int(content_range.rsplit('/', 1)[1])
	content_length = response.headers.get('Content-Length')
	if content_length is None:
		return None
	return offset + int(content_length)


def download_resumable(url: str, destination: Path, expected_size: int | None) -> None:
	destination.parent.mkdir(parents=True, exist_ok=True)
	partial = destination.with_name(destination.name + '.part')
	offset = partial.stat().st_size if partial.exists() else 0
	headers = {'User-Agent': 'MindPilot-Table1-Reproduction/1.0'}
	if offset:
		headers['Range'] = f'bytes={offset}-'
	request = urllib.request.Request(url, headers=headers)
	try:
		response = urllib.request.urlopen(request, timeout=120)
	except urllib.error.HTTPError as error:
		if error.code == 416 and expected_size is not None and offset == expected_size:
			os.replace(partial, destination)
			return
		raise

	status = getattr(response, 'status', response.getcode())
	if offset and status != 206:
		print(f'[restart] server ignored Range for {destination.name}', flush=True)
		partial.unlink()
		offset = 0
		response.close()
		request = urllib.request.Request(url, headers={
			'User-Agent': 'MindPilot-Table1-Reproduction/1.0'})
		response = urllib.request.urlopen(request, timeout=120)

	total = _content_total(response, offset)
	mode = 'ab' if offset else 'wb'
	downloaded = offset
	with response, partial.open(mode) as handle:
		while True:
			chunk = response.read(CHUNK_SIZE)
			if not chunk:
				break
			handle.write(chunk)
			downloaded += len(chunk)
			if total:
				print(
					f'\r[download] {destination.name}: '
					f'{downloaded / 2**20:.1f}/{total / 2**20:.1f} MiB',
					end='',
					flush=True,
				)
	print()
	if expected_size is not None and downloaded != expected_size:
		raise ValueError(
			f'Incomplete download for {destination}: expected {expected_size}, got {downloaded}')
	if total is not None and downloaded != total:
		raise ValueError(
			f'Incomplete HTTP transfer for {destination}: expected {total}, got {downloaded}')
	os.replace(partial, destination)


def download_with_retries(
		url: str,
		destination: Path,
		expected_size: int | None,
		attempts: int = 6) -> None:
	"""Retry transient network failures while retaining the resumable .part file."""
	for attempt in range(1, attempts + 1):
		try:
			download_resumable(url, destination, expected_size)
			return
		except (OSError, urllib.error.URLError, TimeoutError) as error:
			if attempt == attempts:
				raise
			delay = min(2 ** attempt, 16)
			print(
				f'[retry {attempt}/{attempts}] {destination.name}: {error}; '
				f'resuming in {delay}s',
				flush=True,
			)
			time.sleep(delay)


def write_manifest(path: Path, assets: list[dict], catalog: dict) -> None:
	payload = {
		'schema_version': 1,
		'created_utc': datetime.now(timezone.utc).isoformat(),
		'catalog': str(SOURCE_CATALOG),
		'model_count': len(catalog['models']),
		'assets': assets,
	}
	temporary = path.with_name(path.name + '.tmp')
	with temporary.open('w') as handle:
		json.dump(payload, handle, indent=2)
	os.replace(temporary, path)


def parse_args(argv=None) -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument(
		'--output_dir',
		default=Path(os.environ.get('PRETRAIN_WEIGHTS_DIR', SCRIPT_DIR)),
		type=Path,
	)
	parser.add_argument('--manifest', default=None, type=Path)
	parser.add_argument('--verify_only', action='store_true')
	parser.add_argument('--models', nargs='*', default=None)
	return parser.parse_args(argv)


def main(argv=None) -> None:
	args = parse_args(argv)
	catalog = load_json(SOURCE_CATALOG, None)
	if not catalog or len(catalog.get('models', [])) != 9:
		raise ValueError('weight_sources.json must describe exactly nine models')
	manifest_path = args.manifest or (
		DEFAULT_MANIFEST if args.output_dir.resolve() == SCRIPT_DIR else args.output_dir / 'assets_manifest.json')
	prior_manifest = load_json(manifest_path, {})
	selected = set(args.models or [model['name'] for model in catalog['models']])
	unknown = selected - {model['name'] for model in catalog['models']}
	if unknown:
		raise ValueError(f'Unknown models: {sorted(unknown)}')

	assets = []
	for model in catalog['models']:
		if model['name'] not in selected:
			continue
		for file_spec in model['files']:
			relative = file_spec['relative_path']
			destination = args.output_dir / relative
			prior = prior_lock(prior_manifest, relative)
			expected_size, expected_sha = expected_identity(file_spec, prior)
			if destination.exists():
				try:
					identity = verify(destination, expected_size, expected_sha)
					print(f'[verified] {relative}', flush=True)
				except ValueError:
					if args.verify_only:
						raise
					print(f'[invalid] {relative}; downloading a fresh verified copy', flush=True)
					destination.unlink()
					download_with_retries(file_spec['url'], destination, expected_size)
					identity = verify(destination, expected_size, expected_sha)
			else:
				if args.verify_only:
					raise FileNotFoundError(destination)
				download_with_retries(file_spec['url'], destination, expected_size)
				identity = verify(destination, expected_size, expected_sha)
			assets.append({
				'model': model['name'],
				'architecture': model['architecture'],
				'version': model['version'],
				'source_repository': model['source_repository'],
				'official_url': file_spec['url'],
				'relative_path': relative,
				**identity,
			})

	write_manifest(manifest_path, assets, catalog)
	print(f'Wrote verified asset manifest: {manifest_path}')


if __name__ == '__main__':
	try:
		main()
	except KeyboardInterrupt:
		print('\nInterrupted; .part files were retained for resume.', file=sys.stderr)
		raise SystemExit(130)
