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
mse.csv, figure_data.npz, appendix_channel_var.pdf, appendix_time_point_var.pdf, appendix_pearson_sample.pdf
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
    """Two columns of panels at their printed size, so that the font sizes below are the sizes on the page."""
    rows = int(np.ceil(len(subjects) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(6.28, 1.31 * rows + 0.45), squeeze=False)
    for ax, sub in zip(axes.flat, subjects):
        ax.set_title(f'sub-{sub:02d}', fontsize=9, pad=4)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=7.5, width=0.6, length=2.5)
    for ax in axes.flat[len(subjects):]:
        ax.set_visible(False)
    return fig, axes


def finish(fig, axes, xlabel, ylabel, path):
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel, fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=9, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.26 / fig.get_figheight()), h_pad=0.7, w_pad=1.0)
    fig.align_ylabels(axes[:, 0])
    fig.savefig(path)
    plt.close(fig)


def plot(data, output_dir):
    """Draw the three figures from the arrays that main() saves in figure_data.npz."""
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'axes.linewidth': 0.6})
    subjects, times = data['subjects'], data['times_ms']
    signals = [('real', 'Real EEG'), *DNNS.items()]

    fig, axes = panels(subjects)
    for ax, variance in zip(axes.flat, data['channel_variance']):
        for i, (key, label) in enumerate(signals):
            ax.bar(np.arange(len(CHANNELS)) + (i - 1) * 0.27, variance[i], 0.27, color=BAR_COLORS[key], label=label)
        ax.set_xticks(range(len(CHANNELS)), CHANNELS, rotation=90, fontsize=7)
        ax.set_xlim(-0.7, len(CHANNELS) - 0.3)
    finish(fig, axes, 'Channel', 'Variance', os.path.join(output_dir, 'appendix_channel_var.pdf'))

    fig, axes = panels(subjects)
    for ax, variance in zip(axes.flat, data['time_variance']):
        for (key, label), values in zip(signals, variance):  # values: (channels, times)
            mean, sem = values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(CHANNELS))
            ax.plot(times, mean, color=LINE_COLORS[key], linewidth=1.2, label=label)
            ax.fill_between(times, mean - sem, mean + sem, color=LINE_COLORS[key], alpha=0.2, linewidth=0)
        ax.set_xlim(times[0], times[-1])
        ax.set_ylim(bottom=0)
    finish(fig, axes, 'Time after image onset (ms)', 'Variance',
           os.path.join(output_dir, 'appendix_time_point_var.pdf'))

    fig, axes = panels(subjects)
    for ax, r in zip(axes.flat, data['image_correlation']):
        bins = np.linspace(r.min(), r.max(), 31)
        for (dnn, label), values in zip(DNNS.items(), r):
            ax.hist(values, bins, facecolor=(HIST_COLORS[dnn], 0.6), edgecolor=(0, 0, 0, 0.8), linewidth=0.5,
                    label=label)
    finish(fig, axes, "Pearson's r per image", 'Images', os.path.join(output_dir, 'appendix_pearson_sample.pdf'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eeg_data_dir', default=EEG_DATA_DIR)
    parser.add_argument('--synthetic_dir', default=os.path.join(PROJECT_DIR, 'synthetic_eeg_end_to_end'))
    parser.add_argument('--output_dir', default=os.path.join(PROJECT_DIR, 'results', 'synthetic_eeg_comparison'))
    parser.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 11)))
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows, channel_variance, time_variance, image_correlation = [], [], [], []
    for sub in args.subjects:
        real, times = load_real(os.path.join(args.eeg_data_dir, f'sub-{sub:02d}', 'preprocessed_eeg_test.npy'))
        synthetic = {(dnn, pretrained): load_synthetic(os.path.join(
            args.synthetic_dir, f'sub-{sub:02d}_{dnn}_pretrained-{pretrained}_synthetic_eeg_test.npy'))
            for pretrained in (True, False) for dnn in DNNS}
        rows.append((sub, [((eeg - real) ** 2).mean() for eeg in synthetic.values()], real.var()))
        print(f'sub-{sub:02d} MSE ' + ' '.join(f'{x:.4f}' for x in rows[-1][1]), flush=True)

        # The figures show the pretrained networks
        pretrained = [synthetic[dnn, True] for dnn in DNNS]
        channel_variance.append([eeg.var(axis=(0, 2)) for eeg in (real, *pretrained)])
        time_variance.append([eeg.var(axis=0) for eeg in (real, *pretrained)])  # across images
        image_correlation.append([sample_correlation(eeg, real) for eeg in pretrained])

    write_mse(rows, os.path.join(args.output_dir, 'mse.csv'))
    data = {'subjects': np.array(args.subjects), 'times_ms': times, 'channel_variance': np.array(channel_variance),
            'time_variance': np.array(time_variance), 'image_correlation': np.array(image_correlation)}
    np.savez(os.path.join(args.output_dir, 'figure_data.npz'), **data)
    plot(data, args.output_dir)


if __name__ == '__main__':
    main()
