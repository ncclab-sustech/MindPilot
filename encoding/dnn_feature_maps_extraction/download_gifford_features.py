#!/usr/bin/env python3
"""Download the official Gifford PCA features needed by the main-candidate track."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


OSF_PROJECT_NODE = '3jk45'
OSF_NODE = 'wnbm3'  # Public "DNN feature maps" component of the project.
OSF_PROJECT = f'https://osf.io/{OSF_PROJECT_NODE}/'
OSF_PROVIDER = 'figshare'
OSF_API_ROOT = f'https://api.osf.io/v2/nodes/{OSF_NODE}/files/{OSF_PROVIDER}/'
MODELS = ('alexnet', 'resnet50', 'cornet_s', 'moco')
SPLITS = ('training', 'test')
CHUNK_SIZE = 8 * 1024 * 1024
RANGE_CACHE_BLOCK = 8 * 1024 * 1024


def request_json(url: str) -> dict:
	for attempt in range(1, 7):
		request = urllib.request.Request(
			url, headers={'User-Agent': 'MindPilot-Table1-Reproduction/1.0'})
		try:
			with urllib.request.urlopen(request, timeout=120) as response:
				return json.load(response)
		except (OSError, urllib.error.URLError, TimeoutError):
			if attempt == 6:
				raise
			time.sleep(min(2 ** attempt, 16))
	raise AssertionError('unreachable')


def list_collection(url: str):
	while url:
		payload = request_json(url)
		yield from payload.get('data', [])
		url = payload.get('links', {}).get('next')


def walk_osf(url: str = OSF_API_ROOT, prefix: str = ''):
	for item in list_collection(url):
		attributes = item['attributes']
		name = attributes['name']
		path = f'{prefix}/{name}'.lstrip('/')
		if attributes['kind'] == 'folder':
			related = item['relationships']['files']['links']['related']['href']
			yield from walk_osf(related, path)
		else:
			yield path, item


def normalized_model(path: str) -> str | None:
	normalized = path.lower().replace('-', '_').replace(' ', '_')
	aliases = {
		'alexnet': ('alexnet',),
		'resnet50': ('resnet50', 'resnet_50'),
		'cornet_s': ('cornet_s', 'cornets'),
		'moco': ('moco',),
	}
	for model, candidates in aliases.items():
		if any(candidate in normalized for candidate in candidates):
			return model
	return None


def normalized_split(path: str) -> str | None:
	name = Path(path).name.lower()
	for split in SPLITS:
		if f'pca_feature_maps_{split}' in name:
			return split
	return None


def select_archives(entries) -> dict[str, tuple[str, dict]]:
	targets = {}
	for path, item in entries:
		model = normalized_model(path)
		if model and path.lower().endswith('.zip'):
			if model in targets:
				raise ValueError(
					f'Multiple OSF archives for {model}: {targets[model][0]} and {path}')
			targets[model] = (path, item)
	return targets


def member_for_split(archive: zipfile.ZipFile, split: str) -> str:
	candidates = []
	for name in archive.namelist():
		normalized = name.lower().replace('_', '-').replace(' ', '-')
		file_name = Path(name).name.lower()
		if (
				'pretrained-true' in normalized
				and 'layers-all' in normalized
				and file_name == f'pca_feature_maps_{split}.npy'):
			candidates.append(name)
	if len(candidates) != 1:
		raise ValueError(
			f'Expected one pretrained-True/layers-all {split} PCA member, got {candidates}')
	return candidates[0]


def extract_member(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
	destination.parent.mkdir(parents=True, exist_ok=True)
	temporary = destination.with_name(destination.name + '.part')
	with archive.open(member) as source, temporary.open('wb') as target:
		while True:
			chunk = source.read(CHUNK_SIZE)
			if not chunk:
				break
			target.write(chunk)
	os.replace(temporary, destination)


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open('rb') as handle:
		for chunk in iter(lambda: handle.read(CHUNK_SIZE), b''):
			digest.update(chunk)
	return digest.hexdigest()


def figshare_file_id(item: dict) -> str:
	return item['links']['html'].rstrip('/').rsplit('/', 1)[-1]


def archive_identity(item: dict) -> dict:
	"""Read size/hash metadata exposed by OSF's Figshare proxy."""
	request = urllib.request.Request(
		item['links'].get('move', item['links']['download']),
		headers={'User-Agent': 'MindPilot-Table1-Reproduction/1.0'},
		method='HEAD',
	)
	with urllib.request.urlopen(request, timeout=120) as response:
		metadata_header = response.headers.get('X-Waterbutler-Metadata')
		if metadata_header:
			metadata = json.loads(metadata_header)['attributes']
			size = metadata.get('size')
			md5 = metadata.get('extra', {}).get('hashes', {}).get('md5')
		else:
			# Some urllib/HTTP combinations follow the Waterbutler redirect all
			# the way to S3, where only Content-Length remains available.
			metadata = item.get('attributes', {})
			size = response.headers.get('Content-Length') or metadata.get('size')
			md5 = metadata.get('extra', {}).get('hashes', {}).get('md5')
		if size is None:
			raise ValueError('OSF/Figshare response omitted the archive size')
	return {
		'size_bytes': int(size),
		'md5': md5,
	}


class HTTPRangeReader(io.RawIOBase):
	"""Seekable, cached reader for a remote ZIP served with byte ranges."""

	def __init__(self, url: str, size: int):
		super().__init__()
		self.url = url
		self.size = int(size)
		self.position = 0
		self.cache: dict[int, bytes] = {}

	def readable(self) -> bool:
		return True

	def seekable(self) -> bool:
		return True

	def tell(self) -> int:
		return self.position

	def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
		if whence == os.SEEK_SET:
			position = offset
		elif whence == os.SEEK_CUR:
			position = self.position + offset
		elif whence == os.SEEK_END:
			position = self.size + offset
		else:
			raise ValueError(f'Unsupported whence: {whence}')
		if position < 0:
			raise ValueError('Negative seek position')
		self.position = min(position, self.size)
		return self.position

	def _fetch_block(self, block: int) -> bytes:
		if block in self.cache:
			return self.cache[block]
		start = block * RANGE_CACHE_BLOCK
		end = min(start + RANGE_CACHE_BLOCK, self.size) - 1
		request = urllib.request.Request(
			self.url,
			headers={
				'User-Agent': 'MindPilot-Table1-Reproduction/1.0',
				'Range': f'bytes={start}-{end}',
			},
		)
		for attempt in range(1, 7):
			try:
				with urllib.request.urlopen(request, timeout=120) as response:
					status = getattr(response, 'status', response.getcode())
					if status != 206:
						raise ValueError(
							f'Figshare server ignored byte range {start}-{end}: HTTP {status}')
					data = response.read()
				if len(data) != end - start + 1:
					raise ValueError(
						f'Incomplete byte range {start}-{end}: got {len(data)} bytes')
				break
			except (OSError, urllib.error.URLError, TimeoutError):
				if attempt == 6:
					raise
				time.sleep(min(2 ** attempt, 16))
		# Keep the current and neighboring blocks; ZIP reads are overwhelmingly
		# sequential but jump between the central directory and member payloads.
		self.cache[block] = data
		if len(self.cache) > 4:
			self.cache.pop(next(iter(self.cache)))
		return data

	def read(self, size: int = -1) -> bytes:
		if self.position >= self.size:
			return b''
		if size is None or size < 0:
			size = self.size - self.position
		size = min(size, self.size - self.position)
		parts = []
		remaining = size
		while remaining:
			block = self.position // RANGE_CACHE_BLOCK
			within = self.position % RANGE_CACHE_BLOCK
			data = self._fetch_block(block)
			piece = data[within:within + remaining]
			if not piece:
				raise EOFError(f'Empty remote ZIP range at byte {self.position}')
			parts.append(piece)
			self.position += len(piece)
			remaining -= len(piece)
		return b''.join(parts)


def validate_pca(path: Path, split: str) -> tuple[int, int]:
	import numpy as np

	data = np.load(path, allow_pickle=True).item()
	if set(data) != {'all_layers'}:
		raise ValueError(f'{path}: expected only all_layers, got {list(data)}')
	shape = data['all_layers'].shape
	expected_rows = 16540 if split == 'training' else 200
	if shape[0] != expected_rows or shape[1] < 3000:
		raise ValueError(
			f'{path}: expected ({expected_rows}, >=3000), got {shape}')
	if not np.isfinite(data['all_layers']).all():
		raise ValueError(f'{path}: PCA features contain non-finite values')
	return int(shape[0]), int(shape[1])


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument('--project_dir', required=True, type=Path)
	parser.add_argument('--list', action='store_true')
	parser.add_argument('--manifest', default=None, type=Path)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	entries = list(walk_osf())
	if args.list:
		for path, _item in entries:
			lower = path.lower()
			if 'pca_feature_maps' in lower or any(model in lower for model in MODELS):
				print(json.dumps({
					'path': path,
					'size': _item['attributes'].get('size'),
					'extra': _item['attributes'].get('extra'),
					'links': _item.get('links', {}),
				}))
		return

	targets = select_archives(entries)
	missing = set(MODELS) - set(targets)
	if missing:
		raise FileNotFoundError(f'Missing official Gifford archives on OSF: {sorted(missing)}')

	assets = []
	for model in MODELS:
		osf_path, item = targets[model]
		identity = archive_identity(item)
		file_id = figshare_file_id(item)
		direct_url = f'https://ndownloader.figshare.com/files/{file_id}'
		reader = HTTPRangeReader(direct_url, identity['size_bytes'])
		with zipfile.ZipFile(reader) as archive:
			for split in SPLITS:
				member = member_for_split(archive, split)
				destination = (
					args.project_dir / f'dnn_feature_maps_{model}' / 'pca_feature_maps' /
					model / 'pretrained-True' / 'layers-all' /
					f'pca_feature_maps_{split}.npy')
				member_size = archive.getinfo(member).file_size
				if not destination.exists() or destination.stat().st_size != member_size:
					print(f'[extract] {model}/{split}: {member}', flush=True)
					extract_member(archive, member, destination)
				rows, columns = validate_pca(destination, split)
				assets.append({
					'model': model,
					'split': split,
					'track': 'main_candidate_gifford_official',
					'osf_node': OSF_NODE,
					'osf_path': osf_path,
					'archive_member': member,
					'archive_size_bytes': identity['size_bytes'],
					'archive_md5': identity['md5'],
					'selective_http_range_extraction': True,
					'official_url': item['links'].get('html', OSF_PROJECT),
					'download_url': direct_url,
					'version': item['attributes'].get('current_version'),
					'relative_path': str(destination.relative_to(args.project_dir)),
					'size_bytes': destination.stat().st_size,
					'sha256': sha256_file(destination),
					'rows': rows,
					'columns': columns,
				})

	manifest = args.manifest or args.project_dir / 'gifford_feature_manifest.json'
	with manifest.open('w') as handle:
		json.dump({
			'schema_version': 1,
			'created_utc': datetime.now(timezone.utc).isoformat(),
			'official_project': OSF_PROJECT,
			'assets': assets,
		}, handle, indent=2)
	print(f'Wrote Gifford PCA feature manifest: {manifest}')


if __name__ == '__main__':
	main()
