"""Why PSD targets are hard to optimize: spectra, similarity between images, and prediction of unseen scores.

For every subject and the 200 test images:
- the share of power up to 8 Hz, and the average similarity of two images for PSD and for semantic features;
- the correlation of the EEG similarity with the CLIP similarity, and with the similarity in edge energy;
- the correlation between predicted and true scores of unseen images, for a GP fitted to 46 images. It compares two scores
  (cosine of the spectra, cosine of the log spectra minus their average) and two inputs of the GP (CLIP embeddings,
  five low-level image statistics).

usage: python rerun_v4/psd_analysis.py      after run.py train; needs no GPU; writes psd_analysis.json and .pdf to summary/
"""

import argparse
from multiprocessing import Pool

import numpy as np

from closed_loop import low_level
from common import N_TEST, load_config, psd_features, run_dir, synthetic_path, write_json
from train import load_images, pool_path

SEEN = 46  # images evaluated before the last guided round of a closed loop
OTHER = ~np.eye(N_TEST, dtype=bool)
PREDICTIONS = (("SS", "CLIP"), ("PSD", "CLIP"), ("PSD", "Low-level"), ("Log-PSD", "CLIP"), ("Log-PSD", "Low-level"))


def cosine(x):
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def squared_distance(x):
    return ((x[:, None] - x[None]) ** 2).sum(-1)


def agreement(a, b):
    """Correlation of two similarity matrices over the other images, averaged over the targets."""
    return float(np.mean([np.corrcoef(a[t][OTHER[t]], b[t][OTHER[t]])[0, 1] for t in range(N_TEST)]))


def prediction(scores, kernel, noise, standardize=True):
    """Correlation between predicted and true scores of the unseen images, averaged over the targets.

    standardize=False fits the raw rewards, as the gradient guidance does by default.
    """
    rng, out = np.random.default_rng(0), []
    for target in range(N_TEST):
        others = np.delete(np.arange(N_TEST), target)
        seen = rng.choice(others, SEEN, replace=False)
        unseen, rewards = np.setdiff1d(others, seen), scores[target][seen]
        if standardize:
            rewards = (rewards - rewards.mean()) / rewards.std()
        weights = np.linalg.solve(kernel[np.ix_(seen, seen)] + noise * np.eye(SEEN), rewards)
        out.append(np.corrcoef(kernel[np.ix_(unseen, seen)] @ weights, scores[target][unseen])[0, 1])
    return float(np.mean(out))


def analyze(job):
    config, subject = job
    from mne.time_frequency import psd_array_multitaper

    eeg = np.load(synthetic_path(config, subject, config["encoders"]["search"], "test"))
    freqs = psd_array_multitaper(np.asarray(eeg[0], dtype=np.float64), 250, adaptive=True, normalization="full",
                                 verbose=0)[1]
    features = psd_features(eeg)
    power = features.reshape(N_TEST, -1, len(freqs)).sum(1)  # (images, frequencies)
    log = np.log(features)
    similarity = {"SS": cosine(np.load(pool_path(config, subject))["search"].astype(np.float64)),
                  "PSD": cosine(features), "Log-PSD": cosine(log - log.mean(0))}

    clip = np.array(load_images(config, "clip", "test"), dtype=np.float64)
    low = low_level(np.array(load_images(config, "pixels", "test")))
    low = (low - low.mean(0)) / low.std(0)
    gp, distance = config["gp"], squared_distance(low)
    kernels = {"CLIP": (gp["outputscale"] * np.exp(-squared_distance(clip) / 2 / gp["lengthscale"] ** 2), gp["noise"]),
               "Low-level": (gp["outputscale"] * np.exp(-distance / 2 / np.median(distance)), 0.1)}
    between_photos = cosine(clip)
    return {"subject": subject, "freqs": freqs.tolist(),
            "spectrum": (power.mean(0) / power.mean(0).sum()).tolist(),
            "power_up_to_8hz": float(power[:, freqs <= 8].sum() / power.sum()),
            "mean_similarity": {k: float(similarity[k][OTHER].mean()) for k in ("SS", "PSD")},
            "histogram": {k: np.histogram(similarity[k][OTHER], np.linspace(-0.6, 1, 81))[0].tolist() for k in ("SS", "PSD")},
            "r_with_clip": {k: agreement(similarity[k], between_photos) for k in ("SS", "PSD")},
            "r_with_edge_energy": agreement(similarity["PSD"], -np.abs(low[:, None, 3] - low[None, :, 3])),
            "prediction": {f"{score}, {space}": prediction(similarity[score], *kernels[space])
                           for score, space in PREDICTIONS},
            "prediction_raw": {k: prediction(similarity[k], *kernels["CLIP"], standardize=False) for k in ("SS", "PSD")}}


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"SS": "#e09a76", "PSD": "#96686a", "Log-PSD": "#c79a9b"}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.35), gridspec_kw={"width_ratios": [1, 1, 2]})

    def band(axis, x, values, color):
        mean, spread = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else 0
        axis.plot(x, mean, color=color, linewidth=1.4)
        axis.fill_between(x, mean - spread, mean + spread, color=color, alpha=0.35, linewidth=0)

    freqs, spectra = np.array(rows[0]["freqs"]), 100 * np.array([row["spectrum"] for row in rows])
    show = (freqs >= 1) & (freqs <= 30)
    band(axes[0], freqs[show], spectra[:, show], colors["PSD"])
    axes[0].set(title="Spectra", xlabel="Frequency (Hz)", ylabel="Share of power (%)", xlim=(0, 30), ylim=(0, None))
    centers = np.linspace(-0.59, 0.99, 80)
    for key, name in (("SS", "Semantic"), ("PSD", "PSD")):
        counts = np.array([row["histogram"][key] for row in rows])
        band(axes[1], centers, 100 * counts / counts.sum(1, keepdims=True), colors[key])
        axes[1].plot([], [], color=colors[key], label=name)
    axes[1].set(title="Image pairs", xlabel="Cosine similarity", ylabel="Image pairs (%)", ylim=(0, None))
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    for i, (score, space) in enumerate(PREDICTIONS):
        values = np.array([row["prediction"][f"{score}, {space}"] for row in rows])
        axes[2].bar(i, values.mean(), 0.66, color=colors[score], alpha=0.5)
        axes[2].plot(np.full(len(values), i), values, "o", color=colors[score], markersize=3)
    axes[2].set(title="Prediction of unseen scores", ylabel="Correlation r")
    axes[2].set_xticks(range(len(PREDICTIONS)), [f"{score}\n{space}" for score, space in PREDICTIONS])
    fig.tight_layout(pad=0.3, w_pad=1)
    fig.savefig(path)
    plt.close(fig)


def main(config, workers):
    with Pool(workers) as processes:
        rows = processes.map(analyze, [(config, subject) for subject in config["subjects"]], chunksize=1)
    folder = run_dir(config) / "summary"
    write_json(folder / "psd_analysis.json", rows)
    plot(rows, folder / "psd_analysis.pdf")

    def show(name, values):
        print(f"{name:55s} {np.mean(values):.3f} [{min(values):.3f}, {max(values):.3f}]")

    show("share of power up to 8 Hz", [row["power_up_to_8hz"] for row in rows])
    for key in ("SS", "PSD"):
        show(f"cosine similarity of two images, {key}", [row["mean_similarity"][key] for row in rows])
        show(f"correlation with CLIP similarity, {key}", [row["r_with_clip"][key] for row in rows])
    show("correlation with edge-energy similarity, PSD", [row["r_with_edge_energy"] for row in rows])
    for score, space in PREDICTIONS:
        show(f"prediction of unseen scores, {score}, {space}", [row["prediction"][f"{score}, {space}"] for row in rows])
    for key in ("SS", "PSD"):
        show(f"prediction of unseen scores, {key}, CLIP, raw rewards", [row["prediction_raw"][key] for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="main")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    main(load_config(args.mode), args.workers)
