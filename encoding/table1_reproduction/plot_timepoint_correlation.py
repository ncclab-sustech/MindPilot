#!/usr/bin/env python3
"""Time-resolved accuracy of the linearizing encoding models (Fig. A.7).

Uses the synthetic test EEG written by run_ols_and_evaluate.py and the same 100 split-halves as Table 1, so
the 60-500 ms average of every curve is the value of that model and subject in Table 1. The averages are
printed and saved for comparison.

    python table1_reproduction/plot_timepoint_correlation.py --synthetic_dirs <output_dir>/synthetic ... \\
        --eeg_data_dir <Preprocessed_data_250Hz> --output_dir <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ENCODING_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ENCODING_DIR / 'synthesizing_eeg_data'), str(ENCODING_DIR)]

from encoding_config import load_npy_dict  # noqa: E402
from table1_reproduction.metrics import CORRECTED_SLICE, model_split_performance, split_half_metrics  # noqa: E402
from table1_reproduction.run_ols_and_evaluate import BRAIN_REGIONS, load_subject_test  # noqa: E402

# One color per network, the tab20 palette of the published figure
STYLES = {
	'alexnet': ('AlexNet', '#1f77b4'),
	'cornet_s': ('CORnet-S', '#aec7e8'),
	'resnet50': ('ResNet50', '#ff7f0e'),
	'moco': ('MoCo', '#ffbb78'),
	'vit_b_32': ('ViT', '#2ca02c'),
	'openclip_vit_b_32': ('OpenCLIP', '#98df8a'),
	'dino_vit_b_16': ('DINO', '#d62728'),
	'dino2_vit_b_14': ('DINOv2', '#ff9896'),
	'synclr_vit_b_16': ('SynCLR', '#9467bd'),
}
SUBJECTS = range(1, 11)


def load_prediction(path: Path) -> np.ndarray:
	"""Synthetic test EEG (images, channels, times) in the channel order of load_subject_test."""
	data = load_npy_dict(path)
	names = list(data['ch_names'])
	return data['synthetic_data']['all_layers'][:, [names.index(c) for c in BRAIN_REGIONS['posterior_canonical']]]


def compute_curves(synthetic_dirs: list[Path], eeg_data_dir: Path) -> dict[str, np.ndarray]:
	"""Correlation averaged over splits and channels, (subjects, times), per model, and the noise ceiling."""
	curves = {name: [] for name in (*STYLES, 'noise_ceiling_low')}
	for subject in SUBJECTS:
		y_test, times = load_subject_test(eeg_data_dir / f'sub-{subject:02d}' / 'preprocessed_eeg_test.npy')
		curves['noise_ceiling_low'].append(split_half_metrics(y_test)['noise_ceiling_low'].mean(axis=(0, 1)))
		for model in STYLES:
			paths = [p for d in synthetic_dirs
					if (p := d / model / f'sub-{subject:02d}' / 'synthetic_eeg_test.npy').is_file()]
			if len(paths) != 1:
				raise FileNotFoundError(f'{len(paths)} synthetic EEG files for {model}, sub-{subject:02d}')
			curves[model].append(model_split_performance(y_test, load_prediction(paths[0])).mean(axis=(0, 1)))
		print(f'sub-{subject:02d} done', flush=True)
	return {'times_ms': times * 1000, **{name: np.array(c) for name, c in curves.items()}}


def plot(curves: dict[str, np.ndarray], path: Path) -> None:
	plt.rcParams.update({
		'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
		'mathtext.fontset': 'custom', 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
	# Printed size, so that the font sizes below are the sizes on the page
	fig, axes = plt.subplots(4, 3, figsize=(6.28, 6.6), sharex=True, sharey=True)
	times = curves['times_ms']
	panels = [(f'sub-{s:02d}', {k: v[i] for k, v in curves.items() if k != 'times_ms'})
			for i, s in enumerate(SUBJECTS)]
	panels.append(('Mean of 10 subjects', {k: v.mean(axis=0) for k, v in curves.items() if k != 'times_ms'}))
	for ax, (title, values) in zip(axes.flat, panels):
		ax.axvspan(60, 500, color='#f2f2f2', linewidth=0)
		ax.fill_between(times, 0, values['noise_ceiling_low'], color='#d9d9d9', linewidth=0,
				label='Lower noise ceiling')
		for model, (label, color) in STYLES.items():
			ax.plot(times, values[model], color=color, linewidth=0.9, label=label)
		ax.set_title(title, fontsize=9, fontweight='bold' if title.startswith('Mean') else 'normal')
		ax.set_xlim(times[0], times[-1])
		ax.spines[['top', 'right']].set_visible(False)
		ax.tick_params(labelsize=7.5, width=0.6, length=2.5, labelbottom=True)
	for ax in axes[:, 0]:
		ax.set_ylabel("Pearson's $R$", fontsize=8.5)
	for ax in (*axes[-1, :2], axes[-2, 2]):
		ax.set_xlabel('Time after onset (ms)', fontsize=8.5)
	axes[-1, -1].axis('off')
	handles, labels = axes[0, 0].get_legend_handles_labels()
	axes[-1, -1].legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.26), frameon=False, fontsize=8.5,
			handlelength=2.6, labelspacing=0.25, borderaxespad=0)
	fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6)
	fig.subplots_adjust(left=0.085)
	fig.savefig(path)
	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('--synthetic_dirs', type=Path, nargs='+', required=True)
	parser.add_argument('--eeg_data_dir', type=Path, required=True)
	parser.add_argument('--output_dir', type=Path, required=True)
	args = parser.parse_args()
	args.output_dir.mkdir(parents=True, exist_ok=True)

	curves = compute_curves(args.synthetic_dirs, args.eeg_data_dir)
	np.savez(args.output_dir / 'timepoint_correlation.npz', **curves)
	for name in (*STYLES, 'noise_ceiling_low'):
		window = curves[name][:, CORRECTED_SLICE].mean(axis=1) * 100
		print(f'{name:18s} 60-500 ms: {window.mean():.2f} ({window.std(ddof=1):.2f})')
	plot(curves, args.output_dir / 'fig-correlation_all_models.pdf')


if __name__ == '__main__':
	main()
