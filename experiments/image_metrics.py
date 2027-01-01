"""Image metrics of Table 2: PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP and SwAV.

Compares one image per target with its target image, for the 200 test images of THINGS-EEG2. The definitions follow the
evaluation code of MindEye: all images are resized to 425 x 425 pixels first. AlexNet, Inception and CLIP (OpenAI
ViT-L/14) are two-way identification accuracies: the share of the other 199 targets that are less similar to the image
than its own target is. SwAV is the correlation distance, where lower is better.

usage: python experiments/image_metrics.py --images outputs/iclr2026 [--random_search 1]

--images is the output folder of exp-heuristic_generation_with_guidance_anyfeature.py after all 200 targets, or a folder
with 200 images whose sorted names follow the order of the target images. A row for the chance level is always added.
--random_search SUBJECT adds the best of 64 random test images by SS. It needs the models of rerun_v4/ (run.py train).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import models
from torchvision import transforms as T
from torchvision.models.feature_extraction import create_feature_extractor

ROOT = Path(__file__).resolve().parents[1]
SWAV_URL = "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar"
IMAGENET = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP = T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
DRAWS, BUDGET = 500, 64  # random searches per target, images per search
SUFFIXES = (".jpg", ".jpeg", ".png")


def unit(x):
    """Center every row and scale it to length 1: the inner product of two rows is their Pearson correlation."""
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def smooth(x):
    return gaussian_filter(x, 1.5, truncate=3.5)


class Images:
    """Everything that the metrics need from one set of images."""

    def __init__(self, paths, networks, device):
        pixels = torch.stack([T.functional.resize(T.functional.to_tensor(Image.open(path).convert("RGB")), [425, 425],
                                                  antialias=True) for path in paths])
        self.features = {name: unit(self.run(network, pixels, device)) for name, network in networks.items()}
        self.pixels = unit(pixels.flatten(1).numpy())
        self.gray = (pixels.numpy().astype(np.float64) * np.array([0.2125, 0.7154, 0.0721])[:, None, None]).sum(1)
        self.mean = np.stack([smooth(x) for x in self.gray])
        self.var = np.stack([smooth(x * x) for x in self.gray]) - self.mean ** 2

    @staticmethod
    @torch.no_grad()
    def run(network, pixels, device, batch_size=20):
        return torch.cat([network(pixels[i:i + batch_size].to(device)).flatten(1).float().cpu()
                          for i in range(0, len(pixels), batch_size)]).numpy()


def load_networks(device, clip_weight=None, swav_weight=None):
    """Functions from images in [0, 1] to features. The weights are downloaded on the first run."""
    import open_clip

    def layer(network, name, size):
        extract, resize = create_feature_extractor(network.to(device).eval(), [name]), T.Resize(size, antialias=True)
        return lambda x: extract(IMAGENET(resize(x)))[name]

    alexnet = models.alexnet(weights="IMAGENET1K_V1")
    inception = models.inception_v3(weights="IMAGENET1K_V1")
    clip = open_clip.create_model("ViT-L-14-quickgelu", pretrained=clip_weight or "openai").to(device).eval()
    weight = (torch.load(swav_weight, map_location="cpu", weights_only=True) if swav_weight
              else torch.hub.load_state_dict_from_url(SWAV_URL, map_location="cpu"))
    weight = {key.replace("module.", ""): value for key, value in weight.items()}
    swav = models.resnet50()
    missing = swav.load_state_dict({k: v for k, v in weight.items() if not k.startswith(("prototypes", "projection"))},
                                   strict=False)
    if set(missing.missing_keys) != {"fc.weight", "fc.bias"} or missing.unexpected_keys:
        raise ValueError(f"Unexpected SwAV weights: {missing}")
    return {"AlexNet(2)": layer(alexnet, "features.4", 256), "AlexNet(5)": layer(alexnet, "features.11", 256),
            "Inception": layer(inception, "avgpool", 342),
            "CLIP": lambda x: clip.encode_image(CLIP(T.functional.resize(x, 224, antialias=True))),
            "SwAV": layer(swav, "avgpool", 224)}


def ssim(a, i, b, j):
    """SSIM of image i of a and image j of b: Gaussian window with sigma 1.5, data range 1."""
    mean_a, mean_b = a.mean[i], b.mean[j]
    covariance = smooth(a.gray[i] * b.gray[j]) - mean_a * mean_b
    value = ((2 * mean_a * mean_b + 1e-4) * (2 * covariance + 9e-4)
             / ((mean_a ** 2 + mean_b ** 2 + 1e-4) * (a.var[i] + b.var[j] + 9e-4)))
    return value[5:-5, 5:-5].mean()


def compare(targets, i, images, j):
    """All metrics for the pairs (target i[k], image j[k]), as arrays over k."""
    i, j = np.asarray(i), np.asarray(j)
    out = {"PixCorr": (targets.pixels[i] * images.pixels[j]).sum(1),
           "SSIM": np.array([ssim(targets, a, images, b) for a, b in zip(i, j)])}
    for name, features in targets.features.items():
        r = features @ images.features[name][j].T  # (all targets, pairs)
        own = r[i, np.arange(len(i))]
        out[name] = 1 - own if name == "SwAV" else (r < own).sum(0) / (len(features) - 1)
    return out


def chance_level(targets, repeats=10):
    """Target images in random order, without any image at its own place."""
    rng, n, scores = np.random.default_rng(0), len(targets.pixels), []
    while len(scores) < repeats:
        order = rng.permutation(n)
        if (order != np.arange(n)).all():
            scores.append(compare(targets, np.arange(n), targets, order))
    return {name: np.mean([s[name] for s in scores], axis=0) for name in scores[0]}


def random_search(targets, similarity):
    """Mean over random searches: the best image by SS among 64 of the other images. similarity: (targets, images)."""
    rng, n, pairs = np.random.default_rng(0), len(similarity), []
    for i in range(n):
        others = np.delete(np.arange(n), i)
        for _ in range(DRAWS):
            shown = rng.choice(others, BUDGET, replace=False)
            pairs.append((i, shown[similarity[i, shown].argmax()]))
    pairs, count = np.unique(pairs, axis=0, return_counts=True)
    i, j = pairs.T
    return {name: np.bincount(i, values * count) / DRAWS for name, values in compare(targets, i, targets, j).items()}


def simulated_similarity(subject):
    """SS between the simulated EEG of every pair of test images, from the models of rerun_v4/."""
    sys.path.insert(0, str(ROOT / "rerun_v4"))
    from common import load_config, similarity
    from train import pool_path

    features = np.load(pool_path(load_config("main"), subject))["search"]
    return np.stack([similarity(features, target) for target in features])


def image_paths(folder):
    """best_reward.png of every run of the generation script (the folders are named by time), or the images of a folder."""
    runs = sorted(Path(folder).glob("*/exp*/best_reward.png"))
    return runs or sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in SUFFIXES)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True)
    parser.add_argument("--targets", default=os.environ.get("MINDPILOT_IMAGE_DIR", str(ROOT / "test_images")))
    parser.add_argument("--random_search", type=int, metavar="SUBJECT")
    parser.add_argument("--clip_weight", help="local file of OpenAI CLIP ViT-L/14")
    parser.add_argument("--swav_weight", help="local file swav_800ep_pretrain.pth.tar")
    parser.add_argument("--out", help="JSON file for the values of every target")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    target_paths, paths = image_paths(args.targets), image_paths(args.images)
    if len(paths) != len(target_paths):
        parser.error(f"{len(paths)} images for {len(target_paths)} targets")
    networks = load_networks(args.device, args.clip_weight, args.swav_weight)
    targets = Images(target_paths, networks, args.device)
    everyone = np.arange(len(target_paths))
    rows = {"Chance level": chance_level(targets)}
    if args.random_search:
        rows["Random search"] = random_search(targets, simulated_similarity(args.random_search))
    rows["Images"] = compare(targets, everyone, Images(paths, networks, args.device), everyone)

    print(" " * 14 + "".join(f"{name:>12s}" for name in rows["Images"]))
    for row, values in rows.items():
        print(f"{row:14s}" + "".join(f"{v.mean():12.3f}" for v in values.values()))
    if args.out:
        Path(args.out).write_text(json.dumps({row: {name: v.tolist() for name, v in values.items()}
                                              for row, values in rows.items()}))


if __name__ == "__main__":
    main()
