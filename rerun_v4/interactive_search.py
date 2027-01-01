"""Algorithm 1 (interactive search) on fixed image pools. No image is generated.

The pools are rebuilt from the THINGS database as described in the paper: 50 categories with up to 12 images each.
The 200 test categories of THINGS-EEG2 form four such pools, and each of the 200 test images is the target once, in
the pool that contains its category. The target image itself is not in the pool. All EEG is predicted by the AlexNet
encoding model; the image found by the search is also scored with the ResNet-50 encoding model.

random          10 new random images per round
algorithm1      Eqs. (1)-(3) of the paper, experiments/value_table.py
algorithm1_raw  the same without the division by the standard deviation in Eq. (3)

usage: python rerun_v4/interactive_search.py --prepare --out FOLDER [--device cpu]    images and features of the pools
       python rerun_v4/interactive_search.py --subject 1 --out FOLDER                 one subject, writes sub-01.npz
       python rerun_v4/interactive_search.py --summarize --out FOLDER                 all subjects, writes the tables
Options of the last two, for the control analyses (use one FOLDER/NAME each; the features are read from FOLDER):
  --variant with_target   the target images of the 50 categories are in the pool as well
  --variant recorded      the target is the EEG recorded for the target image
  --variant shuffled      the CLIP similarities belong to other images: the search must fall back to random sampling
"""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from closed_loop import Subject
from common import (
    ClipEncoder, ImageSource, eeg_features, encoder_path, linear_encoder, load_atms, load_config, normalize_images,
    resize224, write_atomic, write_json,
)
from summarize import holm, sign_flip_p
from value_table import ValueTable

POOLS, PER_CATEGORY, SHOWN, ROUNDS = 4, 12, 10, 50
SEEDS, GRID_SEEDS, GRID_ROUNDS = 5, 2, 10
GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
RULES = ("random", "algorithm1", "algorithm1_raw")
MEASURES = ("best", "heldout", "clip", "drawn", "same_category", "target_found")
VARIANTS = ("main", "with_target", "recorded", "shuffled")


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --------------------------------------------------------------------------- features of the pools

def choose_images(test_names, folder, rng):
    """Up to 12 images of every test category, without the test image: (files, category of each file)."""
    files, categories = [], []
    for k, name in enumerate(test_names):
        concept, target = name.split("/")[1].split("_", 1)[1], name.split("/")[-1]
        others = sorted(p.name for p in (folder / concept).glob("*.jpg") if p.name != target)
        chosen = sorted(rng.permutation(others)[:PER_CATEGORY].tolist())
        files += [f"{concept}/{name}" for name in chosen]
        categories += [k] * len(chosen)
    return files, np.array(categories)


def prepare(config, out, device):
    folder = Path(config["paths"]["things"])
    files, categories = choose_images(ImageSource(config["paths"]["images"]).test, folder, np.random.default_rng(20261227))
    write_json(out / "files.json", files)
    np.save(out / "category.npy", categories)

    def read(function, names):
        with ThreadPoolExecutor(16) as pool:
            return list(pool.map(lambda name: function(Image.open(folder / name).convert("RGB")), names))

    pixels = np.stack(read(resize224, files))
    if not (out / "clip.npy").exists():
        clip = ClipEncoder(config["paths"]["openclip_weight"], device)
        embeds = np.concatenate([clip.images(torch.stack(read(clip.preprocess, files[i:i + 64]))).cpu().numpy()
                                 for i in range(0, len(files), 64)])
        write_atomic(out / "clip.npy", lambda tmp: np.save(tmp, embeds))
        del clip
    for role, dnn in config["encoders"].items():
        missing = [s for s in config["subjects"] if not (out / f"sub-{s:02d}_{role}.npy").exists()]
        if not missing:
            continue
        # One regression for all subjects: the kernel, the slow part, does not depend on the subject
        states = [torch.load(encoder_path(config, s, dnn), map_location="cpu", weights_only=True) for s in missing]
        joint = {"beta": torch.cat([s["beta"] for s in states], 1), "intercept": torch.cat([s["intercept"] for s in states])}
        encoder = linear_encoder(config, dnn, joint, device)
        # Every call reads the training features once, so the batches are large
        with torch.no_grad():
            eeg = np.concatenate([encoder(normalize_images(pixels[i:i + 800], device)).cpu().numpy()
                                  for i in range(0, len(pixels), 800)])
        eeg = eeg.reshape(len(pixels), len(missing), 17, 250).swapaxes(0, 1)
        for subject, values in zip(missing, eeg):
            features = eeg_features(load_atms(config, subject, dnn, device), values, subject, device)
            write_atomic(out / f"sub-{subject:02d}_{role}.npy", lambda tmp: np.save(tmp, features))


def pools():
    """Test categories of the four pools."""
    return np.random.default_rng(7).permutation(200).reshape(POOLS, 200 // POOLS)


def similarities(config, subject, features, variant="main"):
    """One dictionary per pool: scores (50 targets, images) under both encoders and CLIP, and the CLIP embeddings."""
    brain = Subject(config, subject, "cpu")
    category, clip = np.load(features / "category.npy"), unit(np.load(features / "clip.npy"))
    target_clip = unit(brain.pool_clip)
    eeg = {role: unit(np.load(features / f"sub-{subject:02d}_{role}.npy")) for role in config["encoders"]}
    result = []
    for targets in pools():
        inside = np.isin(category, targets)
        data = {"targets": targets, "embeds": clip[inside], "category": category[inside]}
        for role in eeg:
            goal, images = unit(brain.pool["real" if variant == "recorded" else role])[targets], eeg[role][inside]
            if variant == "with_target":
                images = np.concatenate([images, unit(brain.pool[role])[targets]])
            data[role] = (1 + goal @ images.T) / 2
        if variant == "with_target":
            data["embeds"] = np.concatenate([data["embeds"], target_clip[targets]])
            data["category"] = np.concatenate([data["category"], targets])
        data["clip"] = (1 + target_clip[targets] @ data["embeds"].T) / 2
        result.append(data)
    return result


# --------------------------------------------------------------------------- search

def search(rule, data, row, seed, rounds, alpha=0.1, beta=0.1, embeds=None):
    """One run for the target in this row. Returns (rounds, measures). Every rule starts from the same 10 images.

    seed: a tuple with the subject in it. With the same draws for every subject, the chance error of the draws would
    be shared by all subjects, and the test over subjects would mistake it for a consistent effect.
    """
    target, reward, embeds = int(data["targets"][row]), data["search"][row], data["embeds"] if embeds is None else embeds
    first, rng = np.random.default_rng([*seed, target, 0]), np.random.default_rng([*seed, target, 1])
    table = None if rule == "random" else ValueTable(embeds, alpha=alpha, beta=beta, standardize=rule == "algorithm1")
    seen, out = [], np.full((rounds, len(MEASURES)), np.nan)
    for k in range(rounds):
        free = np.setdiff1d(np.arange(len(reward)), seen)
        if k == 0:
            shown = first.choice(free, SHOWN, replace=False)
        elif table is None:
            shown = rng.choice(free, SHOWN, replace=False)
        else:
            shown = np.array(table.sample(SHOWN, free, rng))
        seen += shown.tolist()
        best = seen[int(np.argmax(reward[seen]))]
        out[k] = (reward[best], data["heldout"][row, best], data["clip"][row, best], reward[shown].mean(),
                  (data["category"][seen] == target).sum(), data["clip"][row, seen].max() > 1 - 1e-9)
        if table is not None:
            table.update(shown.tolist(), reward[shown].tolist())
    return out


def run_subject(config, subject, features, out, variant):
    data = similarities(config, subject, features, variant)
    cells = [(pool, row) for pool in data for row in range(len(pool["targets"]))]

    def mean_run(rule, pool, row, seeds, rounds, *weights):
        embeds = pool["embeds"]
        if variant == "shuffled":  # another permutation for every subject and target
            embeds = embeds[np.random.default_rng([2, subject, int(pool["targets"][row])]).permutation(len(embeds))]
        return np.mean([search(rule, pool, row, (subject, s), rounds, *weights, embeds=embeds) for s in range(seeds)], axis=0)

    result = {"curves": np.stack([[mean_run(rule, *cell, SEEDS, ROUNDS) for cell in cells] for rule in RULES])}
    if variant == "main":
        result["grid"] = np.array([[[mean_run(rule, *cell, GRID_SEEDS, GRID_ROUNDS, a, b)[-1, 0] for cell in cells]
                                    for a, b in itertools.product(GRID, GRID)] for rule in RULES[1:]])
        for role in ("search", "heldout"):
            result[f"r_{role}"] = [np.corrcoef(pool["clip"][row], pool[role][row])[0, 1] for pool, row in cells]
        result["pool_best"], result["pool_mean"] = ([f(pool["search"][row]) for pool, row in cells] for f in (np.max, np.mean))
        clip, eeg = (np.concatenate([pool[k].ravel() for pool in data]) for k in ("clip", "search"))
        result["pairs"] = np.stack([clip, eeg]).astype(np.float32)  # for the scatter plot
    result["targets"] = np.concatenate([pool["targets"] for pool in data])
    np.savez(out / f"sub-{subject:02d}.npz", **result)


def summarize(config, out):
    data = [np.load(out / f"sub-{s:02d}.npz") for s in config["subjects"]]
    by_target = np.stack([d["curves"] for d in data])  # subject, rule, target, round, measure
    curves, result = by_target.mean(2), {}
    rng = np.random.default_rng(0)
    for images in (50, 100, 200, 500):
        k, block = images // SHOWN - 1, {}
        for m, name in enumerate(MEASURES):
            values = {rule: curves[:, i, k, m] for i, rule in enumerate(RULES)}
            tests = {rule: sign_flip_p(values[rule] - values["random"], None) for rule in RULES[1:]}
            adjusted = holm(list(tests.values()))
            block[name] = {"mean": {rule: float(v.mean()) for rule, v in values.items()}, "minus_random": {}}
            for i, rule in enumerate(RULES[1:]):
                grid = by_target[:, i + 1, :, k, m] - by_target[:, 0, :, k, m]
                s, t = grid.shape
                boot = [grid[rng.integers(s, size=s)][:, rng.integers(t, size=t)].mean() for _ in range(2000)]
                block[name]["minus_random"][rule] = {
                    "difference": float(grid.mean()), "ci": np.percentile(boot, [2.5, 97.5]).round(5).tolist(),
                    "subjects_higher": int((grid.mean(1) > 0).sum()), "targets_higher": int((grid.mean(0) > 0).sum()),
                    "p": float(tests[rule]), "p_holm": float(adjusted[i])}
        result[f"after_{images}_images"] = block
    mean = curves[..., 0].mean(0)
    reached = np.flatnonzero(mean[0] >= mean[1, 9])
    result["images_random_needs_for_100"] = int(SHOWN * (reached[0] + 1)) if len(reached) else None
    if "grid" in data[0]:
        result.update(pool_mean=float(np.mean([d["pool_mean"].mean() for d in data])),
                      pool_best=float(np.mean([d["pool_best"].mean() for d in data])),
                      clip_eeg_correlation={k: [float(d[f"r_{k}"].mean()) for d in data] for k in ("search", "heldout")})
        grid = np.stack([d["grid"].mean(-1) for d in data])  # subject, rule, alpha x beta
        result["grid"] = {rule: {"mean": grid[:, i].mean(0).reshape(5, 5).round(4).tolist(),
                                 "sd_over_subjects": grid[:, i].std(0, ddof=1).reshape(5, 5).round(4).tolist()}
                          for i, rule in enumerate(RULES[1:])}
    np.save(out / "curves.npy", curves)
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="main")
    parser.add_argument("--subject", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    settings = load_config(args.mode)
    results = args.out / args.variant
    results.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(settings, args.out, args.device)
    elif args.summarize:
        summarize(settings, results)
    else:
        run_subject(settings, args.subject, args.out, results, args.variant)
