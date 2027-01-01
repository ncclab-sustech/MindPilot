"""Two-way CLIP identification of the best image of every finished run: is it closer to its own target than to another
test photo? Chance is 0.5.

The similarity to the target cannot be compared between photos and generated images: generated images have a lower CLIP
similarity to every photo. Two-way identification compares one image with all photos, so this cancels.

This is the CLIP metric of Table 2: the correlation between the image embeddings of OpenAI CLIP ViT-L/14. The model that
conditions the generator and gives the CLIP score of the runs is another one, OpenCLIP ViT-H-14.

usage: python rerun_v4/two_way.py [--device cuda]      after run.py loop; writes summary/two_way_clip.json
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from closed_loop import budget, is_done, job_path, list_jobs
from common import N_TEST, ImageSource, load_config, rng_for, run_dir, similarity, write_json
from summarize import holm, sign_flip_p
from train import pool_path


class MetricClip:
    """Image embeddings of OpenAI CLIP ViT-L/14, scaled so that their inner product is the Pearson correlation."""

    def __init__(self, weight, device):
        import open_clip
        from torchvision import transforms as T

        self.device = device
        self.model = open_clip.create_model("ViT-L-14-quickgelu", pretrained=str(weight or "openai")).to(device).eval()
        self.preprocess = T.Compose([  # by way of 425 pixels, as in the evaluation of Table 2
            T.Resize((425, 425)), T.ToTensor(), T.Resize((224, 224), antialias=True),
            T.Normalize(open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD)])

    @torch.no_grad()
    def __call__(self, images, batch_size=64):
        """images: PIL images or file paths."""
        def load(image):
            return self.preprocess((image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB"))

        embeds = []
        with ThreadPoolExecutor(8) as threads:
            for i in range(0, len(images), batch_size):
                batch = torch.stack(list(threads.map(load, images[i:i + batch_size]))).to(self.device)
                embeds.append(self.model.encode_image(batch).float().cpu().numpy())
        return standardize(np.concatenate(embeds))


def standardize(embeds):
    """Center every row and scale it to length 1: the inner product of two rows is their Pearson correlation."""
    embeds = np.asarray(embeds, dtype=np.float64)
    embeds = embeds - embeds.mean(axis=1, keepdims=True)
    return embeds / np.linalg.norm(embeds, axis=1, keepdims=True)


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
    clip = MetricClip(config["paths"].get("clip_vitl14_weight"), device)
    source_images = ImageSource(config["paths"]["images"])
    photos = clip([source_images.open(name) for name in source_images.test])
    between_photos, rows, generated = photos @ photos.T, [], []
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
            else:  # embedded together after the loop
                generated.append((len(rows), path.with_suffix("") / f"{best['id']:02d}.jpg"))
                score = np.nan
        rows.append({"source": source, "condition": name, "subject": subject, "target": target, "seed": seed,
                     "two_way": float(score)})
    if generated:
        for (i, _), embed in zip(generated, clip([path for _, path in generated])):
            rows[i]["two_way"] = two_way(photos @ embed, rows[i]["target"])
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
