"""Run one stage of the v4 simulation rerun, or one shard of it.

    python run.py check --mode pilot
    python run.py loop  --mode pilot --shard 0/8

Every stage skips finished work, so an interrupted run continues with the same command.
"""

import argparse
import importlib.util
from pathlib import Path

import torch

import closed_loop
import common
import train
from common import ClipEncoder, ImageSource, load_config, load_real_eeg

STAGES = ("check", "images", "eeg", "basis", "encoder", "atms", "pool", "loop", "summarize")
PACKAGES = ("numpy", "scipy", "sklearn", "torchvision", "einops", "open_clip", "diffusers", "transformers",
            "accelerate", "safetensors", "matplotlib", "PIL", "tqdm")


def check(config):
    """Report every missing file or package at once, before any GPU time is spent."""
    paths = config["paths"]
    problems = [f"package {name} is not installed" for name in PACKAGES if importlib.util.find_spec(name) is None]
    unet = config["generator"].get("backbone", "lightning") + "_unet"
    files = {"images": paths["images"], "openclip_weight": paths["openclip_weight"],
             unet: paths.get(unet), "ip_adapter": paths["ip_adapter"]}
    files.update({f"torchvision_weights.{name}": paths["torchvision_weights"].get(name, "")
                  for name in map(common.backbone, config["encoders"].values())})
    for part in ("unet/config.json", "scheduler/scheduler_config.json", "tokenizer/vocab.json",
                 "tokenizer_2/vocab.json", "text_encoder/config.json", "text_encoder_2/config.json"):
        files[f"sdxl_dir {part}"] = Path(paths["sdxl_dir"]) / part
    files["vae"] = Path(paths["vae_dir"] or Path(paths["sdxl_dir"]) / "vae") / "config.json"
    for subject in config["subjects"]:
        for name in ("preprocessed_eeg_training.npy", "preprocessed_eeg_test.npy"):
            files[f"EEG sub-{subject:02d} {name}"] = Path(paths["eeg_dir"]) / f"sub-{subject:02d}" / name
    problems += [f"{label}: {path or 'not set'} not found" for label, path in files.items()
                 if not path or not Path(path).exists()]
    if Path(paths["images"]).exists():
        source = ImageSource(paths["images"])
        if (len(source.train), len(source.test)) != (common.N_TRAIN, common.N_TEST):
            problems.append(f"images: found {len(source.train)} training and {len(source.test)} test images")
    if not torch.cuda.is_available():
        problems.append("no CUDA device is visible")
    jobs = closed_loop.list_jobs(config)
    guided = sum(config["conditions"][job[2]]["kind"] not in closed_loop.LOOKUP_KINDS for job in jobs)
    print(f"Mode {config['mode']}: {len(jobs)} runs, {guided} of them generate images; output {paths['output_dir']}")
    if problems:
        raise SystemExit("Not ready:\n  " + "\n  ".join(problems))
    print("Ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--mode", choices=("smoke", "pilot", "psd_pilot", "main", "eq3", "screen", "screen_sem", "warm", "long",
                                           "psd_long", "psd_long_controls", "turbo"), required=True)
    parser.add_argument("--shard", default="0/1", help="i/n: do part i of n parts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--config")
    parser.add_argument("--paths")
    parser.add_argument("--allow-missing", action="store_true", help="summarize: use the targets finished so far")
    args = parser.parse_args()
    config = load_config(args.mode, args.config, args.paths)
    shard, shards = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard < shards:
        parser.error("--shard must be i/n with 0 <= i < n")

    def mine(items):
        return list(items)[shard::shards]

    def make_clip():
        return ClipEncoder(config["paths"]["openclip_weight"], args.device)

    subjects, dnns = config["subjects"], list(config["encoders"].values())
    if args.stage == "check":
        check(config)
    elif args.stage == "images":
        if shard == 0:
            train.prepare_images(config, make_clip())
    elif args.stage == "eeg":
        for subject, split in mine((s, split) for s in subjects for split in ("train", "test")):
            load_real_eeg(config, subject, split)
    elif args.stage == "basis":
        for dnn in mine(d for d in dnns if common.is_linear(d)):
            train.fit_linear_basis(config, dnn, args.device)
    elif args.stage == "encoder":
        for subject, dnn in mine((s, d) for s in subjects for d in dnns):
            fit = train.train_linear_encoder if common.is_linear(dnn) else train.train_encoder
            fit(config, subject, dnn, args.device)
    elif args.stage == "atms":
        for subject, source in mine((s, a) for s in subjects for a in train.atms_sources(config)):
            train.train_atms(config, subject, source, args.device)
    elif args.stage == "pool":
        for subject in mine(subjects):
            train.cache_pool(config, subject, args.device)
    elif args.stage == "loop":
        from generator import SDXLGenerator
        jobs = closed_loop.shard_jobs(closed_loop.list_jobs(config), shard, shards)
        closed_loop.run_jobs(config, jobs, args.device, make_clip,
                             lambda clip: SDXLGenerator(config, clip, args.device))
    elif args.stage == "summarize":
        from summarize import summarize
        summarize(config, args.allow_missing)


if __name__ == "__main__":
    main()
