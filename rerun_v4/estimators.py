"""Three surrogates for the guidance, compared step by step: data of Fig. 4B.

The code of the published panel is not available any more. Here every run fits a surrogate once to the same 46 random
pool images (as the condition 'offline'), then refines one random embedding for 25 guidance steps and scores the image
of every step. The scores are only recorded: the surrogate never sees them.

gp      GP mean of the paper (generator.GPSurrogate)
linear  ridge regression, penalty chosen by leave-one-out error
mlp     one hidden layer of 256 units, trained with Adam

All surrogates take steps of the same length, the one of the GP gradient, so that they differ in direction only.

usage: python rerun_v4/estimators.py --out FOLDER [--shard 0/2]    writes one file per run, finished runs are skipped
       python rerun_v4/estimators.py --out FOLDER --summarize      curves and tests over subjects, estimators.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import N_TEST, load_config, rng_for, similarity, write_json
from generator import GPSurrogate
from summarize import holm, sign_flip_p

STEPS, SEEDS = 25, 3
MEASURES = ("ss", "heldout", "clip")
PENALTIES = 10.0 ** np.arange(-2, 7)


class LinearSurrogate:
    """Ridge regression of the cost on the embedding, solved in the space of the images."""

    def fit(self, embeds, cost):
        x = embeds.double()
        self.x_mean, self.y_mean = x.mean(0), cost.mean()
        x, y = x - self.x_mean, cost - self.y_mean
        values, vectors = torch.linalg.eigh(x @ x.T)
        error = {}
        for penalty in PENALTIES:
            hat = vectors @ torch.diag(values / (values + penalty)) @ vectors.T + 1 / len(y)  # 1 / n: the intercept
            error[penalty] = float((((y - hat @ y) / (1 - hat.diagonal())) ** 2).mean())
        self.penalty = min(error, key=error.get)
        self.weights = x.T @ torch.linalg.solve(x @ x.T + self.penalty * torch.eye(len(y), dtype=x.dtype, device=x.device), y)
        return self

    def predict(self, x):
        return (x.double() - self.x_mean) @ self.weights + self.y_mean

    def gradient(self, x):
        return self.weights.expand(len(x), -1).to(x.dtype)


class MLPSurrogate:
    """Inputs and costs are standardized; full-batch Adam with weight decay."""

    def fit(self, embeds, cost, seed=0, hidden=256, steps=500):
        with torch.random.fork_rng(devices=[embeds.device] if embeds.is_cuda else []):
            torch.manual_seed(seed)
            self.net = torch.nn.Sequential(torch.nn.Linear(embeds.shape[1], hidden), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden, 1)).to(embeds.device)
        self.x_mean, self.x_std = embeds.mean(0), embeds.std(0)
        self.y_mean, self.y_std = cost.mean().float(), cost.std().float()
        x, y = (embeds - self.x_mean) / self.x_std, (cost.float() - self.y_mean) / self.y_std
        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(steps):
            optimizer.zero_grad()
            ((self.net(x)[:, 0] - y) ** 2).mean().backward()
            optimizer.step()
        return self

    def predict(self, x):
        return self.net((x.float() - self.x_mean) / self.x_std)[:, 0] * self.y_std + self.y_mean

    def gradient(self, x):
        with torch.enable_grad():
            x = x.detach().float().requires_grad_()
            return torch.autograd.grad(self.predict(x).sum(), x)[0]


def direction(name, surrogate, gp, x):
    """Gradient of the surrogate, rescaled to the length of the GP gradient at x."""
    if name == "gp":
        return gp.gradient(x)
    gradient = surrogate.gradient(x)
    return gradient * gp.gradient(x).norm() / gradient.norm().clamp_min(1e-12)


def refine(config, name, surrogate, gp, start, generator, clip, noise_seed):
    """Images after 0 to STEPS guidance steps, with their embeddings. Same rule as SDXLGenerator.generate."""
    settings, unet = config["generator"], generator.pipe.unet.config
    noise = torch.randn(settings["num_inference_steps"] + 1, 1, unet.in_channels, unet.sample_size, unet.sample_size,
                        generator=torch.Generator("cpu").manual_seed(noise_seed))
    embed, images, embeds = start, [], []
    for step in range(STEPS + 1):
        images.append(generator.sample(embed, noise))
        current = clip.images([images[-1]])
        embeds.append(current)
        size = settings["step_size"] / (1 + settings["step_decay"] * step)
        embed = current - size * direction(name, surrogate, gp, current)
    return images, torch.cat(embeds)


def run(config, brain, target, seed, generator, clip, folder):
    from closed_loop import Task, budget

    task, rng = Task(brain, target, "synthetic"), rng_for(config, 4, brain.subject, target, seed)
    total, generated = budget(config)
    shown = rng.choice(np.setdiff1d(np.arange(N_TEST), [target]), total - generated, replace=False)
    start = torch.from_numpy(rng.standard_normal((1, brain.pool_clip.shape[1])).astype(np.float32)).to(generator.device)
    noise_seed = int(rng.integers(2 ** 31))
    embeds = torch.from_numpy(brain.pool_clip[shown].astype(np.float32)).to(generator.device)
    rewards = task.pool_scores(shown)["ss"]
    gp = GPSurrogate(config["gp"]).fit(embeds, rewards)
    cost = -config["gp"]["reward_scale"] * torch.as_tensor(rewards, dtype=torch.float64, device=embeds.device)
    result = {"subject": brain.subject, "target": int(target), "seed": seed, "best_shown": float(rewards.max())}
    for name, surrogate in (("gp", gp), ("linear", LinearSurrogate().fit(embeds, cost)),
                            ("mlp", MLPSurrogate().fit(embeds, cost, seed))):
        images, found = refine(config, name, surrogate, gp, start, generator, clip, noise_seed)
        scores = {**task.image_scores(images, found.cpu().numpy()), **task.heldout_scores(images)}
        result[name] = {m: [round(float(v), 6) for v in scores[m]] for m in MEASURES}
        if seed == 0:
            images[-1].resize((512, 512)).save(folder / f"sub-{brain.subject:02d}_target-{target:03d}_{name}.jpg", quality=92)
    result["linear"]["penalty"] = float(LinearSurrogate().fit(embeds, cost).penalty)
    return result


def summarize(config, folder):
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("sub-*_seed-*.json"))]
    expected = len(config["subjects"]) * len(config["targets"]) * SEEDS
    if len(runs) != expected:
        raise SystemExit(f"{len(runs)} of {expected} runs are finished")
    out = {"runs": len(runs)}
    for m in MEASURES:
        curves = {name: np.stack([np.mean([r[name][m] for r in runs if r["subject"] == s], axis=0)
                                  for s in config["subjects"]]) for name in ("gp", "linear", "mlp")}
        final = {name: c[:, config["generator"]["refine_steps"]] for name, c in curves.items()}  # the paper uses 15 steps
        tests = {other: final["gp"] - final[other] for other in ("linear", "mlp")}
        p = holm([sign_flip_p(d, None) for d in tests.values()])
        out[m] = {"curves": {name: c.round(5).tolist() for name, c in curves.items()},
                  "gp_minus": {o: {"difference": float(d.mean()), "subjects_higher": int((d > 0).sum()), "p_holm": float(q)}
                               for (o, d), q in zip(tests.items(), p)}}
    write_json(folder / "estimators.json", out)
    for m in MEASURES:
        print(m, {name: np.mean(c, axis=0)[[0, 5, 10, 15, 25]].round(4).tolist() for name, c in out[m]["curves"].items()},
              out[m]["gp_minus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", default="main")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", default="0/1", help="I/N: this process takes every N-th run, starting with run I")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    settings = load_config(args.mode)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(settings, args.out)
        raise SystemExit
    from closed_loop import Subject
    from common import ClipEncoder
    from generator import SDXLGenerator

    encoder = ClipEncoder(settings["paths"]["openclip_weight"], "cuda")
    sdxl, loaded = SDXLGenerator(settings, encoder, "cuda"), None
    index, count = map(int, args.shard.split("/"))
    jobs = [(s, t, k) for s in settings["subjects"] for t in settings["targets"] for k in range(SEEDS)][index::count]
    for subject, image, k in jobs[:args.limit]:
        path = args.out / f"sub-{subject:02d}_target-{image:03d}_seed-{k}.json"
        if path.exists():
            continue
        if loaded is None or loaded.subject != subject:
            loaded = None
            loaded = Subject(settings, subject, "cuda")
        write_json(path, run(settings, loaded, image, k, sdxl, encoder, args.out))
        print(path.name, flush=True)
