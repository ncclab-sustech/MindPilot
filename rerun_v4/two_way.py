"""Two-way CLIP identification of the best image of every finished run: is it closer to its own target than to another
test photo? Chance is 0.5.

The cosine similarity to the target cannot be compared between photos and generated images: generated images have a
lower CLIP similarity to every photo. Two-way identification compares one image with all photos, so this cancels.

usage: python rerun_v4/two_way.py [--device cuda]      after run.py loop; writes summary/two_way_clip.json
"""

import argparse
import json

import numpy as np
import torch
from PIL import Image

from closed_loop import budget, is_done, job_path, list_jobs
from common import N_TEST, ClipEncoder, load_config, rng_for, run_dir, similarity, write_json
from summarize import holm, sign_flip_p
from train import load_images, pool_path


def two_way(similarities, target):
    """Share of the other photos that are less similar to the image than its target is."""
    return float((np.delete(similarities, target) < similarities[target]).mean())


def random_search_photos(config, job, rewards):
    """Best photo of every continuation of a random search; the same draws as closed_loop.run_lookup."""
    subject, _, _, target, seed = job
    first = rng_for(config, subject, target, seed, 0).choice(
        np.setdiff1d(np.arange(N_TEST), [target]), config["loop"]["init_images"], replace=False)
    rng, free = rng_for(config, subject, target, seed, 1), np.setdiff1d(np.arange(N_TEST), [target, *first])
    shown = [np.r_[first, rng.choice(free, budget(config)[0] - len(first), replace=False)]
             for _ in range(config["loop"]["random_continuations"])]
    return [int(s[rewards[s].argmax()]) for s in shown]


def main(config, device):
    photos = np.array(load_images(config, "clip", "test"), dtype=np.float64)
    photos /= np.linalg.norm(photos, axis=1, keepdims=True)
    between_photos, clip, rows = photos @ photos.T, None, []
    for job in sorted(list_jobs(config)):
        subject, source, name, target, seed = job
        kind = config["conditions"][name]["kind"]
        if source == "psd" or kind == "search" or not is_done(config, job):
            continue
        path = job_path(config, job)
        if kind == "random":
            pool = np.load(pool_path(config, subject))
            rewards = similarity(pool["search"], pool["real" if source == "real" else "search"][target])
            score = np.mean([two_way(between_photos[p], target) for p in random_search_photos(config, job, rewards)])
        else:
            reward = "clip" if config["conditions"][name]["reward"] == "target_image" else "ss"
            best = max(json.loads(path.read_text())["records"], key=lambda record: record[reward])
            if best["source"] == "pool":
                score = two_way(between_photos[best["id"]], target)
            else:
                clip = clip or ClipEncoder(config["paths"]["openclip_weight"], device)
                image = Image.open(path.with_suffix("") / f"{best['id']:02d}.jpg").convert("RGB")
                embed = clip.images([image]).cpu().numpy()[0].astype(np.float64)
                score = two_way(photos @ (embed / np.linalg.norm(embed)), target)
        rows.append({"source": source, "condition": name, "subject": subject, "target": target, "seed": seed,
                     "two_way": float(score)})
    write_json(run_dir(config) / "summary" / "two_way_clip.json", rows)
    for source in dict.fromkeys(row["source"] for row in rows):
        means = {name: np.array([np.mean([r["two_way"] for r in rows if (r["source"], r["condition"], r["subject"]) ==
                                          (source, name, s)]) for s in config["subjects"]])
                 for name in dict.fromkeys(r["condition"] for r in rows if r["source"] == source)}
        print(source, {name: round(float(v.mean()), 4) for name, v in means.items()})
        pairs = [(a, b) for a, b in config["comparisons"] if a == "algorithm2" and a in means and b in means]
        p = [sign_flip_p(means[a] - means[b], None) for a, b in pairs]
        for (a, b), adjusted in zip(pairs, holm(p)):
            d = means[a] - means[b]
            print(f"  {a} - {b}: {d.mean():+.4f}, higher in {(d > 0).sum()}/{len(d)} subjects, Holm p {adjusted:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="main")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(load_config(args.mode), args.device)
