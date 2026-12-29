"""Shared parts of the two runners of Table A.4: options, targets, scoring and result files."""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)  # the paths in the config file are relative to the project root
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]

BUDGETS = [5, 10, 50, 200]
SUBJECT = "sub-01"
N_FINAL = 5  # new images generated and scored after the optimization

with open("experiments/benchmark_config_total.json") as f:
    CONFIG = json.load(f)
IMAGE_PATHS = sorted(glob.glob("test_images/*.jpg"))
TARGET_PATHS = sorted(glob.glob("data/clip_embed/*_embed.pt"))
if len(IMAGE_PATHS) != 200 or len(TARGET_PATHS) != 200:
    raise SystemExit("Missing test images or target features. Run: python experiments/prepare_assets.py")


def parse_args(methods):
    selection = CONFIG["target_selection"]
    default_targets = np.sort(np.random.RandomState(selection["random_seed"]).choice(
        200, size=selection["num_targets"], replace=False)).tolist()
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=methods, choices=methods)
    parser.add_argument("--targets", nargs="+", type=int, default=default_targets)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--out", default="outputs/table_a4")
    parser.add_argument("--worker", type=int, default=0, help="index of this process when several share the work")
    parser.add_argument("--workers", type=int, default=1, help="number of processes")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    return args


def load_target(target):
    return torch.load(TARGET_PATHS[target], weights_only=False)


def open_image(index):
    return Image.open(IMAGE_PATHS[index]).convert("RGB")


def run_seed(seed, target):
    """Every run has its own seed, so an interrupted process can resume at any run."""
    return seed * 1000 + target


def result_file(args, target, seed, method):
    return os.path.join(args.out, f"t{target:03d}_s{seed}_{method}.json")


def write_result(args, target, seed, method, budgets, **extra):
    path = result_file(args, target, seed, method)
    with open(path + ".part", "w") as f:
        json.dump(dict(target=target, seed=seed, method=method, budgets=budgets, **extra), f)
    os.replace(path + ".part", path)


def pack(args, target, seed, method, budget, images, scores, **extra):
    """Result of one method at one budget. The best of the new images is saved next to the json file."""
    best = images[int(np.argmax(scores))].resize((384, 384))
    best.save(os.path.join(args.out, f"t{target:03d}_s{seed}_{method}_b{budget}.jpg"), quality=92)
    return dict(final=[float(s) for s in scores], **extra)


def run_all(args, run_one):
    """Call run_one(method, target, seed) for every missing result."""
    units = [(seed, target) for seed in args.seeds for target in args.targets]
    for i, (seed, target) in enumerate(units):
        if i % args.workers != args.worker:
            continue
        for method in args.methods:
            if os.path.exists(result_file(args, target, seed, method)):
                continue
            start = time.time()
            run_one(method, target, seed)
            print(f"DONE target {target} seed {seed} {method} {time.time() - start:.0f}s", flush=True)
