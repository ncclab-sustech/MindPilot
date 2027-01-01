"""Statistics and figure of the closed-loop simulation."""

import csv
import itertools
import json

import numpy as np

from closed_loop import METRICS, budget, is_done, job_path, list_jobs, subject_targets
from common import atms_path, encoder_path, rng_for, run_dir

BASELINES = ("random_search", "random_long", "random_pool")
MIN_SUBJECTS = 6  # with fewer subjects, targets are the unit and the result is exploratory
LABELS = {"random_search": "Random search", "evolution": "No pseudo-model", "mindpilot": "MindPilot without score table",
          "algorithm2": "MindPilot", "algorithm2_std": "MindPilot, standardized scores",
          "algorithm2_zreward": "MindPilot, standardized rewards",
          "offline": "Offline", "warm_update": "Offline start, GP updated",
          "warm_loop": "Offline start, closed loop", "open_long": "Open loop", "update_long": "Closed loop, GP updated",
          "loop_long": "Closed loop", "random_long": "Random search", "target_image": "Target image (oracle)", "mindpilot_late_gp": "GP after 50 images",
          "mindpilot_tuned": "Centered GP, z-scored selection", "value_search": "Value table, search only",
          "evolution_zscore": "Z-scored selection, no GP",
          "value_evolution": "Value table (round-scaled), no GP",
          "mindpilot_value": "Value table (round-scaled) + centered GP",
          "value_evolution_poolref": "Value table, no GP", "mindpilot_value_poolref": "Value table + centered GP",
          "screen_pool_clip": "GP ranks pool images", "screen_pool_low": "GP ranks pool images (low-level)",
          "screen_clip": "GP ranks pool and generated images",
          "screen_low": "GP ranks pool and generated images (low-level)",
          "rank_long": "Closed-loop ranking (low-level)", "rank_long_clip": "Closed-loop ranking (CLIP)",
          "rank_long_open": "Open-loop ranking (low-level)", "evolution_long": "No surrogate",
          "random_pool": "Random search, whole pool"}
STYLE = {"random_search": ("#666666", "--"), "evolution": ("#f47230", "-"), "mindpilot": ("#4a3aa7", "-"),
         "algorithm2": ("#257de0", "-"), "algorithm2_std": ("#00a3a3", "-"),
         "algorithm2_zreward": ("#4a3aa7", "-"),
         "offline": ("#00b894", "-."), "warm_update": ("#4a3aa7", "-."), "warm_loop": ("#00a3a3", "-"),
         "open_long": ("#00b894", "-."), "update_long": ("#4a3aa7", "-"), "loop_long": ("#257de0", "-"),
         "random_long": ("#666666", "--"), "target_image": ("#f2a600", ":"), "mindpilot_late_gp": ("#ee7fac", "-."),
         "mindpilot_tuned": ("#008a17", "-"), "value_search": ("#00a3a3", "-."),
         "evolution_zscore": ("#f47230", "-"),
         "value_evolution": ("#c2369a", ":"), "mindpilot_value": ("#4a3aa7", ":"),
         "value_evolution_poolref": ("#c2369a", "-"), "mindpilot_value_poolref": ("#4a3aa7", "-"),
         "screen_pool_clip": ("#00a3a3", "-."), "screen_pool_low": ("#f47230", "-."), "screen_clip": ("#00a3a3", "-"),
         "screen_low": ("#f47230", "-"), "rank_long": ("#f0807f", "-"), "rank_long_clip": ("#ff69b4", "-"),
         "rank_long_open": ("#5d7500", "-"), "evolution_long": ("#8fa8d6", "-"), "random_pool": ("#005b90", "-")}


# --------------------------------------------------------------------------- statistics

def sign_flip_p(differences, rng, samples=100_000):
    """Two-sided sign-flip permutation test of a zero mean; exact up to 16 units."""
    d = np.asarray(differences, dtype=np.float64)
    if len(d) <= 16:
        signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
        return float((np.abs(signs @ d) >= abs(d.sum()) - 1e-12).mean())
    signs = rng.choice((1, -1), size=(samples, len(d)))
    return float((1 + (np.abs(signs @ d) >= abs(d.sum()) - 1e-12).sum()) / (samples + 1))


def holm(p_values):
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(order)), 0.0
    for step, index in enumerate(order):
        running = max(running, (len(order) - step) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def bootstrap_ci(grid, rng, samples=10_000):
    """95% interval of the mean; resamples subjects and targets. grid: (subjects, targets, ...)."""
    n_subjects, n_targets = grid.shape[:2]
    means = np.empty((samples, *grid.shape[2:]))
    for i in range(samples):
        rows = rng.integers(n_subjects, size=n_subjects)
        columns = rng.integers(n_targets, size=n_targets)
        means[i] = grid[rows][:, columns].mean((0, 1))
    return np.percentile(means, [2.5, 97.5], axis=0)


# --------------------------------------------------------------------------- results

def baseline(conditions):
    """The random search among the conditions. Modes without one are compared with the runs of another mode."""
    return next((name for name in BASELINES if name in conditions), None)


def extend(curves, images):
    """Best-so-far curves over more images: the last score stays."""
    return curves[..., np.minimum(np.arange(images), curves.shape[-1] - 1)]


def load_results(config, allow_missing=False):
    """results[source][condition][metric]: best-so-far scores, (subjects, targets, images); mean over seeds."""
    jobs = list_jobs(config)
    missing = [job for job in jobs if not is_done(config, job)]
    if missing and not allow_missing:
        raise RuntimeError(f"{len(missing)} of {len(jobs)} runs are missing, e.g. {job_path(config, missing[0])}")
    targets = {subject: list(subject_targets(config, subject)) for subject in config["subjects"]}
    shape = (len(targets), max(map(len, targets.values())), len(config["seeds"]))
    results, rounds, seconds = {}, {}, {}
    for job in jobs:
        subject, source, name, target, seed = job
        where = (config["subjects"].index(subject), targets[subject].index(target), config["seeds"].index(seed))
        images = budget(config, config["conditions"][name])[0]
        arrays = results.setdefault(source, {}).setdefault(name, {m: np.full((*shape, images), np.nan) for m in METRICS})
        if job in missing:
            continue
        run = json.loads(job_path(config, job).read_text())
        for metric in METRICS:
            arrays[metric][where] = run["best_so_far"][metric]
        seconds.setdefault((source, name), []).append(run["seconds"])
        for record in run.get("records", []):
            rounds.setdefault((source, name, record["round"]), []).append(record["ss"])
    if missing:  # keep only complete subject x target cells
        for source in results.values():
            complete = np.all([np.isfinite(a["ss"]).all((2, 3)) for a in source.values()], axis=0)
            rows, columns = complete.any(1), complete[complete.any(1)].all(0)
            if not columns.any():
                raise RuntimeError("No target is complete for all conditions yet")
            for arrays in source.values():
                for metric in METRICS:
                    arrays[metric] = arrays[metric][rows][:, columns]
    results = {s: {n: {m: a[m].mean(2) for m in METRICS} for n, a in c.items()} for s, c in results.items()}
    return results, rounds, seconds, len(missing)


def compare(config, conditions):
    """Paired comparisons at the full budget. Positive differences favour the first condition."""
    rng, rows = rng_for(config, 9), []
    pairs = [(a, b) for a, b in config["comparisons"] if a in conditions and b in conditions]
    base = baseline(conditions)
    pairs += [(a, base) for a in conditions if base and a not in {base, *(p[0] for p in pairs)}]
    planned = {tuple(p) for p in config["comparisons"]}
    for metric in METRICS:
        block = []
        for a, b in pairs:
            grid = conditions[a][metric][..., -1] - conditions[b][metric][..., -1]
            grid = -grid if metric.endswith("rank") else grid
            by_subject = grid.shape[0] >= MIN_SUBJECTS
            units = grid.mean(1) if by_subject else grid.ravel()
            low, high = bootstrap_ci(grid, rng)
            block.append({"metric": metric, "a": a, "b": b, "difference": grid.mean(), "ci_low": low,
                          "ci_high": high, "p": sign_flip_p(units, rng), "p_holm": "",
                          "unit": "subject" if by_subject else "subject x target (exploratory)",
                          "units": len(units), "units_positive": int((units > 0).sum())})
        confirmatory = [row for row in block if (row["a"], row["b"]) in planned]
        for row, value in zip(confirmatory, holm([row["p"] for row in confirmatory])):
            row["p_holm"] = value
        rows += block
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()} for row in rows])


def model_rows(config):
    """Accuracy of the encoders (protocol of Table 1) and 200-way test retrieval of the ATM models."""
    rows = []
    for subject in config["subjects"]:
        row = {"subject": subject}
        for dnn in config["encoders"].values():
            accuracy = json.loads(encoder_path(config, subject, dnn).with_suffix(".json").read_text())["accuracy"]
            row[f"encoder_{dnn}_pct"] = accuracy["model_performance"]
            row["noise_ceiling_low_pct"] = accuracy["noise_ceiling_low"]
        for source in [*config["encoders"].values(), "real"]:
            test = json.loads(atms_path(config, subject, source).with_suffix(".json").read_text())["test_200way"]
            row[f"atms_{source}_top1"], row[f"atms_{source}_top5"] = test["top1"], test["top5"]
        rows.append(row)
    return rows


def summarize(config, allow_missing=False):
    results, rounds, seconds, missing = load_results(config, allow_missing)
    out = run_dir(config) / "summary"
    write_csv(out / "models.csv", model_rows(config))
    if rounds:
        write_csv(out / "mean_per_round.csv", [
            {"source": s, "condition": n, "round": r, "mean_ss": float(np.mean(v)), "images": len(v)}
            for (s, n, r), v in sorted(rounds.items())])
    lines = [f"Mode {config['mode']}: {missing} runs missing" if missing else f"Mode {config['mode']}: complete"]
    for source, conditions in results.items():
        final = []
        for name, arrays in conditions.items():
            row = {"condition": name, "seconds_per_run": float(np.mean(seconds[source, name]))}
            for metric in METRICS:
                grid = arrays[metric][..., -1]
                units = grid.mean(1) if len(grid) >= MIN_SUBJECTS else grid.ravel()
                row[f"{metric}_mean"], row[f"{metric}_sd"] = float(units.mean()), float(units.std(ddof=1))
            final.append(row)
        comparisons = compare(config, conditions)
        write_csv(out / f"final_{source}.csv", final)
        if baseline(conditions):
            write_csv(out / f"comparisons_{source}.csv", comparisons)
            plot(config, conditions, out / f"closed_loop_{source}")
        lines.append(f"\nTarget EEG: {source}")
        for row in final:
            lines.append(f"  {row['condition']:18s} SS {row['ss_mean']:.4f}  held-out {row['heldout_mean']:.4f}  "
                         f"CLIP {row['clip_mean']:.4f}  target rank {row['rank_mean']:.1f}, "
                         f"held-out {row['heldout_rank_mean']:.1f}")
        for row in comparisons:
            if row["metric"] != "clip":
                holm_text = f", Holm {row['p_holm']:.4f}" if row["p_holm"] != "" else ""
                lines.append(f"  {row['metric']:12s} {row['a']} - {row['b']}: {row['difference']:+.4f} "
                             f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}], p {row['p']:.4f}{holm_text}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


# --------------------------------------------------------------------------- figure

def plot(config, conditions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "pdf.fonttype": 42})
    rng, names = rng_for(config, 10), [n for n in config.get("figure", conditions) if n in conditions]
    base_name = baseline(conditions)
    others = [n for n in names if n != base_name]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1, 1, 0.8]})

    for name in names:
        color, line = STYLE[name]
        curve = conditions[name]["ss"].mean((0, 1))
        axes[0].plot(np.arange(1, len(curve) + 1), curve, color=color, linestyle=line, linewidth=1.6,
                     label=LABELS[name])
    axes[0].set(title="Best image so far", xlabel="Images evaluated", ylabel="EEG similarity (SS)")

    base = conditions[base_name]
    axes[1].axhline(0, color=STYLE["random_search"][0], linestyle="--", linewidth=1.2)
    for name in others:
        color, line = STYLE[name]
        grid = conditions[name]["ss"]
        images = np.arange(1, grid.shape[-1] + 1)
        grid = grid - extend(base["ss"], len(images))
        low, high = bootstrap_ci(grid, rng, 2000)
        axes[1].fill_between(images, low, high, color=color, alpha=0.13, linewidth=0)
        axes[1].plot(images, grid.mean((0, 1)), color=color, linestyle=line, linewidth=1.6)
    axes[1].set(title="Gain over random search", xlabel="Images evaluated", ylabel="Difference in SS")

    axes[2].axvline(0, color=STYLE["random_search"][0], linestyle="--", linewidth=1.2)
    for row, name in enumerate(others):
        for metric, offset, face in (("ss", -0.16, True), ("heldout", 0.16, False)):
            grid = conditions[name][metric][..., -1] - base[metric][..., -1]
            low, high = bootstrap_ci(grid, rng)
            color = STYLE[name][0]
            axes[2].plot([low, high], [row + offset] * 2, color=color, linewidth=1.6)
            axes[2].plot(grid.mean(), row + offset, "o", color=color, markersize=5,
                         markerfacecolor=color if face else "white", markeredgewidth=1.4)
    axes[2].set_yticks(range(len(others)), [LABELS[n].replace(" (oracle)", "\n(oracle)").replace(", ", ",\n")
                                            for n in others], color="#191919")
    axes[2].invert_yaxis()
    axes[2].set(title="Final gain", xlabel="Difference in SS\n\u25cf AlexNet encoding model\n\u25cb ResNet-50 encoding model")
    for axis in axes:
        axis.title.set_fontsize(8.5)
        axis.grid(axis="x" if axis is axes[2] else "y", color="#e8e8e8", linewidth=0.6)
        axis.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False,
               ncol=min(len(names), 3 if len(names) > 5 else 5),
               fontsize=7, handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92 if len(names) <= 5 else 0.87), w_pad=1.5)
    for suffix in (".pdf", ".png"):
        fig.savefig(f"{path}{suffix}", dpi=200)
    plt.close(fig)
