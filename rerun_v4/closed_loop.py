"""Closed-loop simulation with matched budgets.

Every condition evaluates the same number of images (init_images + 6 per later round, 64 by default)
from the same pool (the 200 THINGS-EEG2 test images without the target), and all conditions of one
subject, target and seed start from the same random images. A generated image counts as one
evaluation, exactly like a pool image.

random_search  only random pool images
evolution      crossover and retrieval of neighbours, no pseudo-model
mindpilot      evolution plus GP guidance of the generated images
value_search   Algorithm 1: pool images only, drawn from the value table
value_evolution, mindpilot_value
               Algorithm 2 without and with GP guidance: the value table picks the pool images and the
               parents of the crossover, instead of the nearest neighbours and the last round
algorithm2, algorithm2_std
               Algorithm 2 with the score table of experiments/value_table.py: the scores pick the parents among
               all images seen so far, new pool images are neighbours of the parents. 'algorithm2' omits the division
               by the standard deviation in Eq. (3), '_std' includes it
screen_clip, screen_low
               the GP ranks candidate images (all unseen pool images, and 8 generated ones) and only the best are
               evaluated; no gradient guidance. Input of the GP: CLIP embeddings or low-level image statistics
screen_pool_clip, screen_pool_low
               the same without generated images
offline        fit the GP once on random pool images, then generate; no feedback in between
warm_update    the same images as offline, but the GP is fitted again after every 2 generated images
warm_loop      as warm_update, and every batch starts from images drawn from the score table instead of from noise
open_long, update_long, loop_long, random_long
               offline, warm_update, warm_loop and random_search with 100 instead of 18 images after the first 46
rank_long, rank_long_clip
               screen_low and screen_clip over many rounds: 46 random pool images, then 2 images per round, all generated
rank_long_open the same without feedback: the GP and the parents of the crossover stay those of the 46 pool images
evolution_long as rank_long without the GP: both crossovers of a round are evaluated, none is ranked
random_pool    random_search until the pool is used up, after the same 46 pool images as the long runs
target_image   mindpilot with the target image itself as the reward (oracle reference)
"""

import json
import time

import numpy as np
import torch

from common import (
    N_TEST, eeg_features, fingerprint, load_atms, load_encoder, predict_eeg, psd_features, resize224, rng_for,
    run_dir, similarity, synthetic_path, target_rank, write_json)
from generator import GPSurrogate
from train import load_images, pool_path
from value_table import ValueTable as PaperTable

METRICS = ("ss", "heldout", "clip", "rank", "heldout_rank")
LOOKUP_KINDS = ("random", "search")  # these conditions generate no images


# --------------------------------------------------------------------------- scoring

class Subject:
    """The simulated brains of one subject and the cached features of the pool."""

    def __init__(self, config, subject, device):
        self.config, self.subject, self.device = config, subject, device
        with np.load(pool_path(config, subject)) as cached:
            self.pool = {key: cached[key] for key in cached.files}
        self.pool_clip = np.array(load_images(config, "clip", "test"))
        self.models, self.psd, self.low = {}, {}, None

    def pool_psd(self, role):
        """PSD features of the predicted EEG of the 200 test images."""
        if role not in self.psd:
            eeg = np.load(synthetic_path(self.config, self.subject, self.config["encoders"][role], "test"))
            self.psd[role] = psd_features(eeg)
        return self.psd[role]

    def pool_low(self):
        if self.low is None:
            self.low = low_level(np.array(load_images(self.config, "pixels", "test")))
        return self.low

    def generated_features(self, images, role, psd=False):
        dnn = self.config["encoders"][role]
        if role not in self.models:
            self.models[role] = (load_encoder(self.config, self.subject, dnn, self.device),
                                 load_atms(self.config, self.subject, dnn, self.device))
        encoder, atms = self.models[role]
        eeg = predict_eeg(encoder, np.stack([resize224(image) for image in images]), self.device)
        return psd_features(eeg) if psd else eeg_features(atms, eeg, self.subject, self.device)


class Task:
    """One target of one subject: turns images into scores.

    source 'synthetic': the target EEG is simulated by the AlexNet encoding model from the target image.
    source 'real':      the target EEG is the recorded average response to the target image.
    source 'psd':       as 'synthetic', but EEG is compared by its power spectra (plain cosine), not by ATM.
    source 'logpsd':    as 'psd', but with log spectra minus the average log spectrum of the 200 pool images.
    The 'heldout' scores come from a ResNet-50 encoding model and its own ATM. They never steer the search.
    """

    def __init__(self, brain, target, source):
        self.brain, self.target = brain, target
        self.psd, self.log = source in ("psd", "logpsd"), source == "logpsd"
        self.pool = {role: brain.pool_psd(role) if self.psd else brain.pool[role] for role in ("search", "heldout")}
        if self.log:  # differences from the average log spectrum of the pool
            self.average = {role: np.log(f).mean(0) for role, f in self.pool.items()}
            self.pool = {role: np.log(f) - self.average[role] for role, f in self.pool.items()}
        self.candidates = {role: brain.pool["real"] if source == "real" else self.pool[role] for role in self.pool}

    def _generated(self, images, role):
        features = self.brain.generated_features(images, role, self.psd)
        return np.log(features) - self.average[role] if self.log else features

    def _eeg_scores(self, features, role):
        # Ranks tell a specific match from a generic image that is similar to every target
        score, rank = {"search": ("ss", "rank"), "heldout": ("heldout", "heldout_rank")}[role]
        return {score: similarity(features, self.candidates[role][self.target], rescale=not self.psd),
                rank: target_rank(features, self.target, self.candidates[role]).astype(float)}

    def _clip_scores(self, embeds):
        return {"clip": similarity(embeds, self.brain.pool_clip[self.target])}

    def pool_scores(self, indices):
        return {**self._eeg_scores(self.pool["search"][indices], "search"),
                **self._eeg_scores(self.pool["heldout"][indices], "heldout"),
                **self._clip_scores(self.brain.pool_clip[indices])}

    def image_scores(self, images, clip_embeds):
        """Scores of generated images that are available during the search."""
        return {**self._eeg_scores(self._generated(images, "search"), "search"),
                **self._clip_scores(clip_embeds)}

    def heldout_scores(self, images):
        return self._eeg_scores(self._generated(images, "heldout"), "heldout")


# --------------------------------------------------------------------------- search steps

def select_parents(rewards, size, rule, rng):
    """Roulette selection without replacement. 'softmax' is the published rule on raw rewards.

    Raw rewards of one round differ by a few hundredths, so 'softmax' is close to uniform sampling.
    'zscore' standardizes them within the round first.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    if rule == "zscore":
        rewards = (rewards - rewards.mean()) / max(rewards.std(), 1e-12)
    elif rule != "softmax":
        raise ValueError(f"Unknown selection rule {rule}")
    weights = np.exp(rewards - rewards.max())
    return rng.choice(len(rewards), size=min(size, len(rewards)), replace=False, p=weights / weights.sum())


class ValueTable:
    """One value per image of the database: the 200 test images, then every generated image.

    Update rule of experiments/exp-interactive_search.ipynb: the rewards of a round are scaled to
    [-1, 1]; an image with a positive reward gains value, one with a negative reward loses value, and
    both spread to all other images in proportion to their CLIP similarity.

    The notebook turns the values into probabilities with a plain softmax. The values sum to 1, so they
    differ by about 1 / N and that softmax is uniform in practice. 'zscore' standardizes them first.

    The rewards are scaled by the range of the round, as in the notebook, whose rounds contain pool images
    only. With "scale": "pool" they are scaled by the range of all pool images seen so far, so that a pool
    image is not penalized just because the generated images of its round score higher.
    """

    def __init__(self, embeds, settings):
        self.settings, self.embeds = settings, np.empty((0, embeds.shape[1]), dtype=np.float32)
        self.values = np.empty(0)
        self.extend(embeds)

    def extend(self, embeds):
        """New images start at the mean value (1 / N for an empty table)."""
        start = self.values.mean() if len(self.values) else 1 / len(embeds)
        self.embeds = np.concatenate([self.embeds, embeds]).astype(np.float32)
        self.unit = self.embeds / np.linalg.norm(self.embeds, axis=1, keepdims=True)
        self.values = np.concatenate([self.values, np.full(len(embeds), start)])

    def update(self, indices, rewards, pool_rewards, epsilon=1e-6):
        """rewards: of the images in indices. pool_rewards: of all pool images seen so far."""
        rewards = np.asarray(rewards, dtype=np.float64)
        reference = pool_rewards if self.settings.get("scale", "round") == "pool" else rewards
        low, high = np.min(reference), np.max(reference)
        for index, scaled in zip(indices, np.clip(2 * (rewards - low) / (high - low + epsilon) - 1, -1, 1)):
            size = 0.5 + 0.5 * abs(scaled)
            rate = self.settings["beta"] * size * abs(scaled) * (self.unit @ self.unit[index])
            rate[index] = self.settings["alpha"] * size
            self.values = (1 - rate) * self.values + (rate if scaled > 0 else 0)
        self.values = np.maximum(self.values, epsilon)
        self.values /= self.values.sum()

    def sample(self, candidates, size, rng):
        """Roulette selection without replacement among the candidate images."""
        candidates = np.asarray(candidates)
        return candidates[select_parents(self.values[candidates], size, self.settings["selection"], rng)]


def crossover(parents, length, rng):
    """Two children: two random parents exchange one contiguous segment."""
    first, second = rng.choice(len(parents), size=2, replace=False)
    a, b = parents[first].copy(), parents[second].copy()
    start = rng.integers(0, len(a) - length + 1)
    segment = slice(start, start + length)
    a[segment], b[segment] = parents[second][segment], parents[first][segment]
    return [a, b]


def retrieve_neighbors(parents, pool_clip, used, top_k, rng):
    """For each parent, one unused pool image out of its top_k nearest neighbours in CLIP space."""
    unit = pool_clip / np.linalg.norm(pool_clip, axis=1, keepdims=True)
    chosen = []
    for parent in parents:
        free = np.array([i for i in range(len(pool_clip)) if i not in used and i not in chosen])
        nearest = free[np.argsort(-(unit[free] @ (parent / np.linalg.norm(parent))))[:top_k]]
        chosen.append(int(rng.choice(nearest)))
    return chosen


class History:
    """All evaluated images in order, with their CLIP embeddings, rewards and scores."""

    def __init__(self, task, reward):
        self.task, self.reward = task, {"eeg": "ss", "target_image": "clip"}[reward]
        self.records, self.embeds, self.images = [], [], []

    def add(self, round_no, scores, embeds, source, ids):
        for i, embed in enumerate(embeds):
            record = {metric: float(values[i]) for metric, values in scores.items()}
            self.records.append({"round": round_no, "source": source, "id": ids[i], **record})
            self.embeds.append(np.asarray(embed, dtype=np.float32))

    def add_pool(self, round_no, indices):
        indices = [int(i) for i in indices]
        self.add(round_no, self.task.pool_scores(indices), self.task.brain.pool_clip[indices], "pool", indices)

    def add_generated(self, round_no, images, embeds):
        ids = range(len(self.images), len(self.images) + len(images))
        self.add(round_no, self.task.image_scores(images, embeds), embeds, "generated", list(ids))
        self.images += images

    def score_heldout(self):
        """Held-out scores of all generated images, after the search has ended."""
        parts = [self.task.heldout_scores(self.images[i:i + 18]) for i in range(0, len(self.images), 18)]
        scores = {metric: np.concatenate([part[metric] for part in parts]) for metric in parts[0]}
        for i, record in enumerate(r for r in self.records if r["source"] == "generated"):
            record.update({metric: float(values[i]) for metric, values in scores.items()})

    def rewards(self, last=0):
        return np.array([r[self.reward] for r in self.records[-last:]])

    def pool_rewards(self):
        return np.array([r[self.reward] for r in self.records if r["source"] == "pool"])

    def last_embeds(self, count):
        return np.stack(self.embeds[-count:])


# --------------------------------------------------------------------------- conditions

def budget(config, condition=None):
    """Images per run, and how many of them are generated. A condition may generate more images than usual."""
    loop = config["loop"]
    generated = (condition or {}).get("generated", 2 * (loop["rounds"] - 1))
    return loop["init_images"] + (loop["rounds"] - 1) * loop["parents"] + generated, generated


def run_lookup(config, condition, task, first, rng):
    """Conditions 'random' and 'search' only look up pool images, so they are run many times.

    Returns the expected curves: the mean over many continuations of the same first images.
    """
    total, _ = budget(config, condition)
    rounds = config["loop"]["rounds"]
    free = np.setdiff1d(np.arange(N_TEST), [task.target, *first])
    if "shared" in condition:  # the pool images that run_screened evaluates before its first generated image
        first = [*first, *rng.choice(free, condition["shared"] - len(first), replace=False)]
        free = np.setdiff1d(free, first)
    curves = []
    for _ in range(config["loop"]["random_continuations"]):
        history = History(task, "eeg")
        if condition["kind"] == "random":
            history.add_pool(1, [*first, *rng.choice(free, total - len(first), replace=False)])
        else:
            history.add_pool(1, first)
            table, chosen, unseen = ValueTable(task.brain.pool_clip, condition["value_table"]), first, free
            for round_no in range(2, rounds + 1):
                table.update(chosen, history.rewards(len(chosen)), history.pool_rewards())
                chosen = table.sample(unseen, (total - len(first)) // (rounds - 1), rng)
                unseen = np.setdiff1d(unseen, chosen)
                history.add_pool(round_no, chosen)
        curves.append(best_so_far(history))
    return {metric: np.mean([c[metric] for c in curves], axis=0) for metric in METRICS}


def run_guided(config, condition, task, first, rng, generator, clip, noise_seed, save_image):
    """Conditions 'loop' and 'offline'."""
    loop, (total, n_generated) = config["loop"], budget(config, condition)
    history = History(task, condition["reward"])

    def surrogate():
        if not condition["guidance"] or len(history.records) < condition.get("gp_min_images", 0):
            return None
        embeds = torch.from_numpy(np.stack(history.embeds)).to(generator.device)
        return GPSurrogate(config["gp"], condition.get("gp_center", False),
                           condition.get("gp_standardize", False)).fit(embeds, history.rewards())

    def evaluate_generated(round_no, starts):
        model = surrogate()
        images = []
        for start in starts:
            number = len(history.images) + len(images)
            start = torch.from_numpy(np.asarray(start, dtype=np.float32))[None].to(generator.device)
            images.append(generator.generate(start, model, noise_seed + number))
            save_image(images[-1], number)
        history.add_generated(round_no, images, np.concatenate([clip.images([i]).cpu().numpy() for i in images]))

    history.add_pool(1, first)
    if condition["kind"] == "offline":
        free = np.setdiff1d(np.arange(N_TEST), [task.target, *first])
        history.add_pool(1, rng.choice(free, total - n_generated - len(first), replace=False))
        starts = rng.standard_normal((n_generated, task.brain.pool_clip.shape[1]))
        batch = condition.get("update_every", n_generated)  # the GP is fitted again before every batch
        table, seen = None, [r["id"] for r in history.records]
        if "paper_table" in condition:
            table = PaperTable(task.brain.pool_clip, **condition["paper_table"])
            table.update(seen, history.rewards())
        for round_no, first_of_batch in enumerate(range(0, n_generated, batch), 2):
            batch_starts = starts[first_of_batch:first_of_batch + batch]
            if table is not None:  # start from the images scored so far, as in the closed loop
                parents = table.sample(loop["parents"], candidates=seen, rng=rng)
                embeds = np.stack([history.embeds[seen.index(i)] for i in parents])
                batch_starts = crossover(embeds, loop["crossover_length"], rng)
            evaluate_generated(round_no, batch_starts)
            if table is not None:
                children = table.extend(history.last_embeds(len(batch_starts)))
                seen += [int(i) for i in children]
                shown = [*(int(i) for i in children), *(int(i) for i in parents)]
                table.update(shown, history.rewards()[[seen.index(i) for i in shown]])
        return history

    if "paper_table" in condition:
        # The table has a row for the target image too. It is never drawn and only enters the sum in Eq. (2)
        table = PaperTable(task.brain.pool_clip, **condition["paper_table"])
        seen, used = [int(i) for i in first], {task.target, *(int(i) for i in first)}  # seen: order of the history
        table.update(seen, history.rewards())
        for round_no in range(2, loop["rounds"] + 1):
            parents = table.sample(loop["parents"], candidates=seen, rng=rng)
            embeds = np.stack([history.embeds[seen.index(i)] for i in parents])
            starts = crossover(embeds, loop["crossover_length"], rng)
            neighbors = retrieve_neighbors(embeds, task.brain.pool_clip, used, loop["neighbors_top_k"], rng)
            evaluate_generated(round_no, starts)
            children = table.extend(history.last_embeds(len(starts)))
            history.add_pool(round_no, neighbors)
            seen += [*children, *neighbors]
            used.update(neighbors)
            # The parents stay in the image set of the round. Their simulated response is known, so this costs no budget
            shown = [*children, *neighbors, *parents]
            table.update(shown, history.rewards()[[seen.index(i) for i in shown]])
        return history

    if "value_table" in condition:
        table, size = ValueTable(task.brain.pool_clip, condition["value_table"]), loop["parents"]
        seen = [int(i) for i in first]  # database indices in the order of the history
        table.update(seen, history.rewards(), history.pool_rewards())
        for round_no in range(2, loop["rounds"] + 1):
            parents = table.embeds[table.sample(seen, size, rng)]
            starts = crossover(parents, loop["crossover_length"], rng)
            shown = table.sample(np.setdiff1d(np.arange(N_TEST), [task.target, *seen]), size, rng)
            evaluate_generated(round_no, starts)
            generated = np.arange(len(table.values), len(table.values) + len(starts))
            table.extend(history.last_embeds(len(starts)))
            history.add_pool(round_no, shown)
            new = [*generated.tolist(), *shown.tolist()]
            table.update(new, history.rewards(len(new)), history.pool_rewards())
            seen += new
        return history

    used = {task.target, *(int(i) for i in first)}
    count = len(first)
    for round_no in range(2, loop["rounds"] + 1):
        chosen = select_parents(history.rewards(count), loop["parents"], condition.get("selection", "softmax"), rng)
        parents = history.last_embeds(count)[chosen]
        starts = crossover(parents, loop["crossover_length"], rng)
        neighbors = retrieve_neighbors(parents, task.brain.pool_clip, used, loop["neighbors_top_k"], rng)
        evaluate_generated(round_no, starts)
        history.add_pool(round_no, neighbors)
        used.update(neighbors)
        count = len(starts) + len(neighbors)
    return history


class ScreenGP:
    """GP on standardized rewards that ranks candidate images before any of them is shown to the simulated brain.

    space 'clip': CLIP embeddings with the kernel of MindPilot. space 'low': five low-level image statistics,
    standardized over the pool, with the median distance as lengthscale.
    """

    def __init__(self, config, space, pool_inputs):
        self.space = space
        self.mean, self.sd = (pool_inputs.mean(0), pool_inputs.std(0)) if space == "low" else (0.0, 1.0)
        x = self.scale(pool_inputs)
        distance = ((x[:, None] - x[None]) ** 2).sum(-1)
        self.square = float(np.median(distance)) if space == "low" else config["gp"]["lengthscale"] ** 2
        self.noise = 0.1 if space == "low" else config["gp"]["noise"]
        self.output = config["gp"]["outputscale"]

    def scale(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.sd

    def kernel(self, a, b):
        return self.output * np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * self.square))

    def fit(self, x, rewards):
        self.x, r = self.scale(x), np.asarray(rewards, dtype=np.float64)
        r = (r - r.mean()) / max(r.std(), 1e-12)
        self.weights = np.linalg.solve(self.kernel(self.x, self.x) + self.noise * np.eye(len(r)), r)
        return self

    def predict(self, x):
        return self.kernel(self.scale(x), self.x) @ self.weights


def low_level(pixels):
    """Luminance, contrast, share of high spatial frequencies, edge energy, saturation of 224 x 224 images."""
    out = []
    row, column = np.indices((224, 224)) - 112
    radius = np.hypot(row, column)
    for image in np.asarray(pixels, dtype=np.float64) / 255:
        gray = image @ [0.299, 0.587, 0.114]
        power = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
        high = power[(radius >= 16) & (radius < 112)].sum() / max(power[(radius >= 1) & (radius < 112)].sum(), 1e-12)
        dy, dx = np.gradient(gray)
        out.append([gray.mean(), gray.std(), np.log(max(high, 1e-12)), np.hypot(dy, dx).mean(),
                    (image.max(2) - image.min(2)).mean()])
    return np.array(out)


def run_screened(config, condition, task, first, rng, generator, clip, noise_seed, save_image):
    """Condition 'screen': the GP chooses the images of a round instead of steering the generator by its gradient.

    Per round: the pool images with the highest predicted scores, and the best of 2 x candidates images generated
    from crossovers of the four best images so far. Rejected candidates are never shown to the simulated brain.
    With candidates = 0 all images come from the pool. Conditions with "generated" first evaluate the 46 pool images of
    the other long runs and then generated images only. "feedback": false keeps the GP and the parents of these 46.
    """
    loop, candidates, space = config["loop"], condition["candidates"], condition["space"]
    history, unused = History(task, condition["reward"]), np.setdiff1d(np.arange(N_TEST), [task.target, *first])
    pool_inputs = np.array(task.brain.pool_clip) if space == "clip" else task.brain.pool_low()
    model, inputs = ScreenGP(config, space, pool_inputs), [pool_inputs[i] for i in first]
    history.add_pool(1, first)
    n_pool, last_round, known = loop["parents"] + (0 if candidates else 2), loop["rounds"], None
    if "generated" in condition:
        total, n_generated = budget(config, condition)
        more = rng.choice(unused, total - n_generated - len(first), replace=False)
        history.add_pool(1, more)
        inputs += [pool_inputs[i] for i in more]
        n_pool, last_round = 0, 1 + n_generated // 2
        if not condition.get("feedback", True):
            known = len(inputs)
    for round_no in range(2, last_round + 1):
        rewards = history.rewards()[:known]
        model.fit(np.stack(inputs[:known]), rewards)
        chosen = unused[np.argsort(-model.predict(pool_inputs[unused]))[:n_pool]]
        if candidates:
            parents = np.stack(history.embeds)[np.argsort(-rewards)[:loop["parents"]]]
            images = []
            for number in range(candidates):
                for start in crossover(parents, loop["crossover_length"], rng):
                    start = torch.from_numpy(np.asarray(start, dtype=np.float32))[None].to(generator.device)
                    images.append(generator.generate(start, None, noise_seed + 1000 * round_no + len(images)))
            embeds = np.concatenate([clip.images([image]).cpu().numpy() for image in images])
            x = embeds if space == "clip" else low_level(np.stack([resize224(image) for image in images]))
            best = np.argsort(-model.predict(x))[:2]
            for i in best:
                save_image(images[i], len(history.images) + int(np.flatnonzero(best == i)[0]))
            history.add_generated(round_no, [images[i] for i in best], embeds[best])
            inputs += [x[i] for i in best]
        if n_pool:
            history.add_pool(round_no, chosen)
            inputs += [pool_inputs[i] for i in chosen]
            unused = np.setdiff1d(unused, chosen)
    return history


def best_so_far(history):
    """Scores of the image with the highest reward among the first n images, for every n."""
    rewards = history.rewards()
    best = np.array([int(np.argmax(rewards[:n])) for n in range(1, len(rewards) + 1)])
    return {metric: np.array([r[metric] for r in history.records])[best] for metric in METRICS}


# --------------------------------------------------------------------------- jobs

def subject_targets(config, subject):
    """All targets, or 'targets_per_subject' of them, spread so that every target is used equally often."""
    targets, count = config["targets"], config.get("targets_per_subject")
    if count is None:
        return targets
    return [target for i, target in enumerate(targets) if (subject + 3 * i) % len(targets) < count]


def list_jobs(config):
    jobs = []
    for subject in config["subjects"]:
        for source, names in config["run_conditions"].items():
            jobs += [(subject, source, name, target, seed) for target in subject_targets(config, subject)
                     for seed in config["seeds"] for name in names]
    return jobs


def shard_jobs(jobs, shard, shards):
    """Every shard gets the same number of jobs per condition: their costs differ by two orders."""
    return sorted(sorted(jobs, key=lambda job: (job[2], job))[shard::shards])


def job_path(config, job):
    subject, source, name, target, seed = job
    return run_dir(config) / "runs" / source / name / f"sub-{subject:02d}_target-{target:03d}_seed-{seed}.json"


def is_done(config, job):
    path = job_path(config, job)
    if not path.exists():
        return False
    if json.loads(path.read_text())["fingerprint"] != fingerprint(config, job[2]):
        raise RuntimeError(f"{path} was made with other settings. Use a new output_dir, or remove the old runs.")
    return True


def run_jobs(config, jobs, device, make_clip, make_generator):
    """make_clip and make_generator are only called when a job needs them."""
    brain, tools = None, {}
    for number, job in enumerate(jobs, 1):
        path = job_path(config, job)
        if is_done(config, job):
            continue
        subject, source, name, target, seed = job
        condition, start = config["conditions"][name], time.time()
        if brain is None or brain.subject != subject:
            brain = task = history = None  # the last task and history still hold the models of the previous subject
            brain = Subject(config, subject, device)
        task = Task(brain, target, source)
        # Two streams, both independent of the condition: common random numbers for paired comparisons
        first_rng, rng = rng_for(config, subject, target, seed, 0), rng_for(config, subject, target, seed, 1)
        first = first_rng.choice(np.setdiff1d(np.arange(N_TEST), [target]), config["loop"]["init_images"],
                                 replace=False)
        result = {"subject": subject, "source": source, "condition": name, "target": target, "seed": seed,
                  "fingerprint": fingerprint(config, name)}
        if condition["kind"] in LOOKUP_KINDS:
            curves = run_lookup(config, condition, task, first, rng)
        else:
            if not tools and condition.get("candidates", 1):
                tools["clip"] = make_clip()
                tools["generator"] = make_generator(tools["clip"])
            noise_seed = int(rng_for(config, subject, target, seed, 2).integers(2 ** 40))
            folder = path.with_suffix("")

            def save_image(image, index):
                folder.mkdir(parents=True, exist_ok=True)
                image.resize((512, 512)).save(folder / f"{index:02d}.jpg", quality=90)

            run = run_screened if condition["kind"] == "screen" else run_guided
            history = run(config, condition, task, first, rng, tools.get("generator"), tools.get("clip"),
                          noise_seed, save_image)
            if history.images:
                history.score_heldout()
            curves, result["records"] = best_so_far(history), history.records
        total = budget(config, condition)[0]
        if len(curves["ss"]) != total:
            raise RuntimeError(f"{name} used {len(curves['ss'])} images instead of {total}")
        result["best_so_far"] = {metric: [round(float(v), 6) for v in curves[metric]] for metric in METRICS}
        result["seconds"] = round(time.time() - start, 1)
        write_json(path, result)
        print(f"[{number}/{len(jobs)}] {path.relative_to(run_dir(config))} "
              f"SS {result['best_so_far']['ss'][-1]:.4f} held-out {result['best_so_far']['heldout'][-1]:.4f} "
              f"{result['seconds']} s", flush=True)
