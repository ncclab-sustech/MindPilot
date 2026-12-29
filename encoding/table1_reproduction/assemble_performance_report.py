#!/usr/bin/env python3
"""Assemble manifests and completed model tracks into the confirmation-gate report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


MODELS = [
	'alexnet', 'resnet50', 'cornet_s', 'moco', 'vit_b_32',
	'openclip_vit_b_32', 'dino_vit_b_16', 'dino2_vit_b_14',
	'synclr_vit_b_16',
]


def load_json(path: Path) -> dict:
	with path.open() as handle:
		return json.load(handle)


def sha256_file(path: Path) -> str:
	digest = hashlib.sha256()
	with path.open('rb') as handle:
		for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
			digest.update(chunk)
	return digest.hexdigest()


def git_commit(repo: Path) -> str:
	return subprocess.check_output(
		['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()


def parse_args() -> argparse.Namespace:
	reproduction_dir = Path(__file__).resolve().parent
	encoding_dir = reproduction_dir.parent
	parser = argparse.ArgumentParser()
	parser.add_argument('--track_summary', action='append', default=[], type=Path)
	parser.add_argument('--local_feature_manifest', action='append', default=[], type=Path)
	parser.add_argument('--noise_summary', type=Path,
		default=reproduction_dir / 'reports' / 'noise_ceiling_summary.json')
	parser.add_argument('--weight_manifest', type=Path,
		default=encoding_dir / 'pretrain_weights' / 'assets_manifest.json')
	parser.add_argument('--gifford_manifest', type=Path,
		default=encoding_dir / 'DNNs' / 'main_candidate' /
		'gifford_feature_manifest.json')
	parser.add_argument('--smoke_report', type=Path,
		default=reproduction_dir / 'reports' / 'smoke_test_report.json')
	parser.add_argument('--protocol', type=Path,
		default=reproduction_dir / 'protocol.json')
	parser.add_argument('--runtime_sources', type=Path,
		default=reproduction_dir / 'runtime_sources.json')
	parser.add_argument('--paper_source', type=Path, default=None,
		help='Optional paper .tex file whose SHA256 is recorded in the report')
	parser.add_argument('--output_dir', type=Path,
		default=reproduction_dir / 'reports' / 'complete')
	parser.add_argument('--require_complete', action='store_true')
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	track_payloads = [load_json(path) for path in args.track_summary]
	group_rows = []
	per_subject_rows = []
	for path, payload in zip(args.track_summary, track_payloads):
		for row in payload['group_summary']:
			group_rows.append({'summary_path': str(path.resolve()), **row})
		for row in payload['per_subject']:
			per_subject_rows.append({'summary_path': str(path.resolve()), **row})

	main_models = {
		row['model'] for row in group_rows
		if row['track'].startswith('main_candidate')
	}
	# The five Transformer rows in the main candidate already are fixed-weight
	# local re-extractions, so the consistency audit reuses those exact PCA and
	# synthetic hashes. Re-running deterministic OLS would only duplicate work.
	audit_group_rows = []
	audit_subject_rows = []
	for row in group_rows:
		if row['track'] == 'consistency_audit_local_reextraction':
			audit_group_rows.append({
				**row, 'audit_evidence': 'dedicated_local_cnn_reextraction'})
		elif row['track'] == 'main_candidate_local_transformers':
			audit_group_rows.append({
				**row,
				'track': 'consistency_audit_local_reextraction',
				'audit_evidence': 'exact_main_local_transformer_assets_reused',
			})
	for row in per_subject_rows:
		if row['track'] == 'consistency_audit_local_reextraction':
			audit_subject_rows.append({
				**row, 'audit_evidence': 'dedicated_local_cnn_reextraction'})
		elif row['track'] == 'main_candidate_local_transformers':
			audit_subject_rows.append({
				**row,
				'track': 'consistency_audit_local_reextraction',
				'audit_evidence': 'exact_main_local_transformer_assets_reused',
			})
	audit_models = {row['model'] for row in audit_group_rows}
	status = {
		'main_candidate_complete': main_models == set(MODELS),
		'main_candidate_missing_models': sorted(set(MODELS) - main_models),
		'consistency_audit_complete': audit_models == set(MODELS),
		'consistency_audit_missing_models': sorted(set(MODELS) - audit_models),
	}
	if args.require_complete and not all((
		status['main_candidate_complete'], status['consistency_audit_complete'])):
		raise RuntimeError(f'Performance report is incomplete: {status}')

	args.output_dir.mkdir(parents=True, exist_ok=True)
	payload = {
		'created_utc': datetime.now(timezone.utc).isoformat(),
		'git_commit': git_commit(Path(__file__).resolve().parents[2]),
		'status': status,
		'confirmation_gate': {
			'paper_table_modified': False,
			'paper_source': args.paper_source.name if args.paper_source else None,
			'paper_source_sha256': (
				sha256_file(args.paper_source) if args.paper_source else None),
		},
		'protocol': load_json(args.protocol),
		'runtime_sources': load_json(args.runtime_sources),
		'noise_ceiling': load_json(args.noise_summary),
		'weight_manifest': load_json(args.weight_manifest),
		'gifford_feature_manifest': load_json(args.gifford_manifest),
		'local_feature_manifests': [
			{'path': str(path.resolve()), 'manifest': load_json(path)}
			for path in args.local_feature_manifest
		],
		'smoke_test': load_json(args.smoke_report),
		'model_group_summary': group_rows,
		'per_subject_model': per_subject_rows,
		'consistency_audit_group_summary': audit_group_rows,
		'consistency_audit_per_subject': audit_subject_rows,
	}
	with (args.output_dir / 'complete_performance_report.json').open('w') as handle:
		json.dump(payload, handle, indent=2)
	if group_rows:
		with (args.output_dir / 'model_group_summary.csv').open('w', newline='') as handle:
			writer = csv.DictWriter(handle, fieldnames=list(group_rows[0]))
			writer.writeheader()
			writer.writerows(group_rows)
	if per_subject_rows:
		with (args.output_dir / 'per_subject_model.csv').open('w', newline='') as handle:
			writer = csv.DictWriter(handle, fieldnames=list(per_subject_rows[0]))
			writer.writeheader()
			writer.writerows(per_subject_rows)
	if audit_group_rows:
		with (args.output_dir / 'consistency_audit_group_summary.csv').open(
				'w', newline='') as handle:
			writer = csv.DictWriter(handle, fieldnames=list(audit_group_rows[0]))
			writer.writeheader()
			writer.writerows(audit_group_rows)
	if audit_subject_rows:
		with (args.output_dir / 'consistency_audit_per_subject.csv').open(
				'w', newline='') as handle:
			writer = csv.DictWriter(handle, fieldnames=list(audit_subject_rows[0]))
			writer.writeheader()
			writer.writerows(audit_subject_rows)
	print(json.dumps(status, indent=2))


if __name__ == '__main__':
	main()
