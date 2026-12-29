"""Compare the synthetic EEG of the end-to-end encoders with the real test EEG (Table A.5, Figs. A.8-A.10).

Real and synthetic EEG store their 17 posterior channels in different orders: the preprocessed files are in
montage order, the encoder output is in the order of BRAIN_REGIONS['occipital_parietal']. Both arrays are
therefore indexed by channel name here, never by position.

Input
-----
<eeg_data_dir>/sub-XX/preprocessed_eeg_test.npy
<synthetic_dir>/sub-XX_<dnn>_pretrained-<True|False>_synthetic_eeg_test.npy
    Output of end_to_end_encoding.py, with the subject, network, and initialization in the file name.

Output
------
mse.csv, appendix_channel_var.pdf, appendix_time_point_var.pdf, appendix_pearson_sample.pdf
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from encoding_config import BRAIN_REGIONS, EEG_DATA_DIR, PROJECT_DIR, align_eeg_times_to_tensor, load_npy_dict

CHANNELS = BRAIN_REGIONS['occipital_parietal']
DNNS = {'alexnet': 'AlexNet', 'cornet_s': 'CORnet-S'}
# Colors of the published figures
BAR_COLORS = {'real': '#eab59f', 'alexnet': '#db7778', 'cornet_s': '#855656'}
LINE_COLORS = {'real': '#1f77b4', 'alexnet': '#ff7f0e', 'cornet_s': '#2ca02c'}
HIST_COLORS = {'alexnet': '#1f77b4', 'cornet_s': '#ff7f0e'}


def select_channels(data, ch_names, axis):
    """Return ``data`` with its channel axis in the order of CHANNELS."""
    ch_names = [str(name) for name in ch_names]
    if len(ch_names) != data.shape[axis]:
        raise ValueError(f'{len(ch_names)} channel names for an axis of length {data.shape[axis]}')
    missing = [name for name in CHANNELS if name not in ch_names]
    if missing:
        raise ValueError(f'Missing posterior channels: {missing}')
    return np.take(data, [ch_names.index(name) for name in CHANNELS], axis=axis)


def load_real(path):
    """Real test EEG averaged over repetitions, (images, channels, times), and the times in ms."""
    data = load_npy_dict(path)
    eeg = select_channels(data['preprocessed_eeg_data'], data['ch_names'], axis=2)
    return eeg.mean(axis=1, dtype=np.float64), align_eeg_times_to_tensor(data['times'], eeg.shape[-1]) * 1000


def load_synthetic(path):
    """Synthetic test EEG, (images, channels, times)."""
    data = load_npy_dict(path)
    eeg = np.asarray(data['synthetic_data']['all_time_points'], dtype=np.float64)
    return select_channels(eeg, data['ch_names'], axis=1)


def sample_correlation(a, b):
    """Pearson correlation of each image over all channels and time points."""
    a, b = (x.reshape(len(x), -1) - x.reshape(len(x), -1).mean(axis=1, keepdims=True) for x in (a, b))
    return (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))


def write_mse(rows, path):
    """MSE of every image, averaged over the test set. Columns: pretrained, then randomly initialized networks."""
    columns = [f'{dnn}_pretrained-{pretrained}' for pretrained in (True, False) for dnn in DNNS]
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subject', *columns, 'average', 'variance_of_real_eeg'])
        for sub, mse, variance in rows:
            writer.writerow([f'sub-{sub:02d}', *(f'{x:.4f}' for x in mse), f'{np.mean(mse):.4f}', f'{variance:.4f}'])
        mean = np.mean([mse for _, mse, _ in rows], axis=0)
        writer.writerow(['average', *(f'{x:.4f}' for x in mean), f'{mean.mean():.4f}',
                         f'{np.mean([v for _, _, v in rows]):.4f}'])


def panels(subjects):
    rows = int(np.ceil(len(subjects) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(7.2, 1.55 * rows + 0.5), squeeze=False)
    for ax, sub in zip(axes.flat, subjects):
        ax.set_title(f'sub-{sub:02d}', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=7, width=0.6, length=2.5)
    for ax in axes.flat[len(subjects):]:
        ax.set_visible(False)
    return fig, axes


def finish(fig, axes, xlabel, ylabel, path):
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()), h_pad=0.8)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eeg_data_dir', default=EEG_DATA_DIR)
    parser.add_argument('--synthetic_dir', default=os.path.join(PROJECT_DIR, 'synthetic_eeg_end_to_end'))
    parser.add_argument('--output_dir', default=os.path.join(PROJECT_DIR, 'results', 'synthetic_eeg_comparison'))
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 11)))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'axes.linewidth': 0.6})

    figures = {name: panels(args.subjects) for name in ('channel', 'time', 'sample')}
    rows = []
    for n, sub in enumerate(args.subjects):
        real, times = load_real(os.path.join(args.eeg_data_dir, f'sub-{sub:02d}', 'preprocessed_eeg_test.npy'))
        synthetic = {(dnn, pretrained): load_synthetic(os.path.join(
            args.synthetic_dir, f'sub-{sub:02d}_{dnn}_pretrained-{pretrained}_synthetic_eeg_test.npy'))
            for pretrained in (True, False) for dnn in DNNS}
        rows.append((sub, [((eeg - real) ** 2).mean() for eeg in synthetic.values()], real.var()))
        print(f'sub-{sub:02d} MSE ' + ' '.join(f'{x:.4f}' for x in rows[-1][1]), flush=True)

        # The figures show the pretrained networks
        signals = [('real', 'Real EEG', real)] + [(dnn, label, synthetic[dnn, True]) for dnn, label in DNNS.items()]
        ax = figures['channel'][1].flat[n]
        for i, (key, label, eeg) in enumerate(signals):
            ax.bar(np.arange(len(CHANNELS)) + (i - 1) * 0.27, eeg.var(axis=(0, 2)), 0.27, color=BAR_COLORS[key], label=label)
        ax.set_xticks(range(len(CHANNELS)), CHANNELS, rotation=60, fontsize=6)

        ax = figures['time'][1].flat[n]
        for key, label, eeg in signals:
            variance = eeg.var(axis=0)  # across images: (channels, times)
            mean, sem = variance.mean(axis=0), variance.std(axis=0, ddof=1) / np.sqrt(len(CHANNELS))
            ax.plot(times, mean, color=LINE_COLORS[key], linewidth=1.2, label=label)
            ax.fill_between(times, mean - sem, mean + sem, color=LINE_COLORS[key], alpha=0.2, linewidth=0)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylim(bottom=0)

        ax = figures['sample'][1].flat[n]
        r = {dnn: sample_correlation(synthetic[dnn, True], real) for dnn in DNNS}
        bins = np.linspace(min(map(np.min, r.values())), max(map(np.max, r.values())), 31)
        for dnn, label in DNNS.items():
            ax.hist(r[dnn], bins, facecolor=(HIST_COLORS[dnn], 0.6), edgecolor=(0, 0, 0, 0.8), linewidth=0.5,
                    label=label)

    write_mse(rows, os.path.join(args.output_dir, 'mse.csv'))
    finish(*figures['channel'], 'Channel', 'Variance', os.path.join(args.output_dir, 'appendix_channel_var.pdf'))
    finish(*figures['time'], 'Time after image onset (ms)', 'Variance',
           os.path.join(args.output_dir, 'appendix_time_point_var.pdf'))
    finish(*figures['sample'], "Pearson's r per image", 'Images',
           os.path.join(args.output_dir, 'appendix_pearson_sample.pdf'))


if __name__ == '__main__':
    main()
