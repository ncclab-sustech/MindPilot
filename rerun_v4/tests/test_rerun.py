"""Tests without real data or weights: python -m unittest discover -s rerun_v4/tests"""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import closed_loop  # noqa: E402
import common  # noqa: E402
import interactive_search  # noqa: E402
import linear_encoder  # noqa: E402
import psd_analysis  # noqa: E402
import summarize  # noqa: E402
import train  # noqa: E402
import two_way  # noqa: E402
from generator import GPSurrogate, SDXLGenerator  # noqa: E402

GP = json.loads((HERE.parent / "config.json").read_text())["gp"]


class FakeClip:
    device = "cpu"

    def images(self, images):
        return torch.stack([image.info["embed"] for image in images])


class FakeGenerator(SDXLGenerator):
    """'Images' carry their embedding, so the real refinement loop runs without SDXL."""

    def __init__(self, config, clip):
        self.settings, self.clip, self.device = config["generator"], clip, "cpu"
        self.pipe = mock.Mock()
        self.pipe.unet.config.in_channels, self.pipe.unet.config.sample_size = 4, 2
        self.samples = 0

    def sample(self, embed, noise):
        self.samples += 1
        image = Image.new("RGB", (32, 32))
        image.info["embed"] = (embed[0] + 0.01 * noise.flatten()[0]).float()
        return image


def make_world(folder, mode="pilot", subjects=(1,), targets=(4, 6), seeds=(0, 1), rounds=10):
    """A toy output folder: random pool embeddings and linear 'brains'."""
    paths = Path(folder) / "paths.json"
    paths.write_text(json.dumps({"output_dir": str(Path(folder) / "out")}))
    config = common.load_config(mode, paths_path=paths)
    config.update(subjects=list(subjects), targets=list(targets), seeds=list(seeds))
    config["loop"].update(rounds=rounds, random_continuations=20)
    config["generator"]["refine_steps"] = 3
    rng = np.random.default_rng(0)
    clip = (rng.normal(size=(1, 1024)) * 0.5 + rng.normal(size=(200, 1024)) * 0.5).astype(np.float32)
    common.write_atomic(common.shared_dir(config) / "images/clip_test.npy", lambda tmp: np.save(tmp, clip))
    brains = {}
    for subject in subjects:
        brains[subject] = {role: rng.normal(size=(1024, 64)).astype(np.float32)
                           for role in ("search", "heldout", "real")}
        pool = {role: clip @ weights for role, weights in brains[subject].items()}
        common.write_atomic(train.pool_path(config, subject), lambda tmp: train._save_npz(tmp, pool))
        for dnn in config["encoders"].values():
            common.write_json(common.encoder_path(config, subject, dnn).with_suffix(".json"),
                              {"accuracy": {"model_performance": 28.0, "noise_ceiling_low": 35.0}})
        for source in train.atms_sources(config):
            common.write_json(common.atms_path(config, subject, source).with_suffix(".json"),
                              {"test_200way": {"top1": 0.3, "top5": 0.6}})

    def generated_features(self, images, role, psd=False):
        return np.concatenate([image.info["embed"].numpy()[None] @ brains[self.subject][role] for image in images])

    return config, mock.patch.object(closed_loop.Subject, "generated_features", generated_features)


def run_world(config, patch, jobs=None):
    generators = []

    def make_generator(clip):
        generators.append(FakeGenerator(config, clip))
        return generators[-1]

    with patch, contextlib.redirect_stdout(io.StringIO()):
        closed_loop.run_jobs(config, jobs or closed_loop.list_jobs(config), "cpu", FakeClip, make_generator)
    return generators


class GPTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.z = torch.randn(12, 1024, generator=generator)
        self.rewards = np.linspace(0.6, 0.9, 12)
        self.x = torch.randn(3, 1024, generator=generator, dtype=torch.float64)

    def test_mean_matches_the_formula(self):
        z, x = self.z.double().numpy(), self.x.numpy()

        def kernel(a, b):
            d = ((a[:, None] - b[None]) ** 2).sum(-1)
            return GP["outputscale"] * np.exp(-d / (2 * GP["lengthscale"] ** 2))

        expected = kernel(x, z) @ np.linalg.solve(kernel(z, z) + GP["noise"] * np.eye(12), -100 * self.rewards)
        surrogate = GPSurrogate(GP).fit(self.z, self.rewards)
        np.testing.assert_allclose(surrogate.predict(self.x).numpy(), expected, rtol=1e-8)

    def test_gradient_matches_autograd(self):
        for center in (False, True):
            surrogate = GPSurrogate(GP, center).fit(self.z, self.rewards)
            x = self.x.clone().requires_grad_(True)
            expected = torch.autograd.grad(surrogate.predict(x).sum(), x)[0]
            torch.testing.assert_close(surrogate.gradient(self.x), expected, rtol=1e-8, atol=1e-10)

    def test_standardized_rewards_ignore_offset_and_scale(self):
        shifted = GPSurrogate(GP, standardize=True).fit(self.z, 0.97 + 0.01 * np.asarray(self.rewards))
        plain = GPSurrogate(GP, standardize=True).fit(self.z, self.rewards)
        torch.testing.assert_close(shifted.gradient(self.x), plain.gradient(self.x), rtol=1e-3, atol=1e-6)
        step = self.x - 0.1 * plain.gradient(self.x)
        self.assertLess(float(plain.predict(step)[0]), float(plain.predict(self.x)[0]))

    def test_descending_the_cost_raises_the_predicted_reward(self):
        surrogate = GPSurrogate(GP, center=True).fit(self.z, self.rewards)
        step = self.x - 1.0 * surrogate.gradient(self.x)
        self.assertTrue((surrogate.predict(step) < surrogate.predict(self.x)).all())

    @unittest.skipIf(__import__("importlib").util.find_spec("gpytorch") is None, "gpytorch is not installed")
    def test_same_step_as_the_original_gpytorch_model(self):
        from pseudo_target_model import PseudoTargetModel

        original = PseudoTargetModel(1024, noise_level=GP["noise"])
        original.add_model_data(self.z, torch.tensor(-100 * self.rewards, dtype=torch.float32))
        expected, _ = original.estimate_pseudo_target(self.x.float(), step_size=30.0)
        actual = self.x - 30.0 * GPSurrogate(GP).fit(self.z, self.rewards).gradient(self.x)
        torch.testing.assert_close(actual.float(), expected, rtol=1e-2, atol=1e-2)


class SearchStepTest(unittest.TestCase):
    def test_retrieval_returns_the_nearest_unused_images(self):
        pool = np.eye(20, dtype=np.float32) + 0.01
        rng = np.random.default_rng(0)
        self.assertEqual(closed_loop.retrieve_neighbors(pool[[3, 7]], pool, {0}, 1, rng), [3, 7])
        chosen = closed_loop.retrieve_neighbors(pool[[3, 3, 3]], pool, {3, 5}, 4, rng)
        self.assertEqual(len(set(chosen)), 3)
        self.assertFalse({3, 5} & set(chosen))

    def test_crossover_swaps_one_segment(self):
        parents = np.stack([np.zeros(1024), np.ones(1024)])
        a, b = closed_loop.crossover(parents, 512, np.random.default_rng(0))
        np.testing.assert_array_equal(a + b, 1)
        self.assertEqual({a.sum(), b.sum()}, {512})
        self.assertLessEqual(np.abs(np.diff(a)).sum(), 2)
        self.assertEqual(parents[0].sum(), 0)

    def test_zscore_selection_prefers_good_images(self):
        rewards = np.array([0.70, 0.71, 0.72, 0.73, 0.74, 0.80])
        counts = {}
        for rule in ("softmax", "zscore"):
            rng = np.random.default_rng(0)
            counts[rule] = np.mean([5 in closed_loop.select_parents(rewards, 2, rule, rng) for _ in range(2000)])
        self.assertAlmostEqual(counts["softmax"], 2 / 6, delta=0.05)  # the published rule: almost uniform
        self.assertGreater(counts["zscore"], 0.7)

    def test_rank_and_similarity(self):
        targets = np.eye(5)
        self.assertEqual(common.target_rank(targets[[2]], 2, targets).tolist(), [1])
        self.assertEqual(common.target_rank([[0, 1, 0.5, 0, 0]], 2, targets).tolist(), [2])
        np.testing.assert_allclose(common.similarity([[1, 0], [-2, 0], [0, 3]], [5, 0]), [1, 0, 0.5])


class ValueTableTest(unittest.TestCase):
    settings = {"alpha": 0.1, "beta": 0.05, "selection": "zscore"}

    @staticmethod
    def original_update(pool, shown, rewards, values):
        """policy_evaluation of exp-interactive_search.ipynb before it used experiments/value_table.py."""
        epsilon, low, high = 1e-6, min(rewards), max(rewards)
        for index, reward in zip(shown, rewards):
            norm = 2 * ((reward - low) / (high - low + epsilon)) - 1
            alpha, beta = 0.1 * (0.5 + 0.5 * abs(norm)), 0.05 * (0.5 + 0.5 * abs(norm))
            values[index] = (1 - alpha) * values[index] + (alpha if norm > 0 else 0)
            similarity = pool @ pool[index]
            for i in range(len(pool)):
                if i != index:
                    spread = beta * similarity[i] * abs(norm)
                    values[i] = (1 - spread) * values[i] + (spread if norm > 0 else 0)
        values = np.maximum(values, epsilon)
        return values / (np.sum(values) + epsilon * len(pool))

    def test_update_matches_the_original_notebook(self):
        rng = np.random.default_rng(0)
        pool = rng.normal(size=(1, 32)) + rng.normal(size=(60, 32))
        table = closed_loop.ValueTable(pool, self.settings)
        expected = np.full(60, 1 / 60)
        for _ in range(4):
            shown, rewards = rng.choice(60, 10, replace=False), rng.uniform(0.5, 0.9, 10)
            table.update(shown, rewards, rewards)
            expected = self.original_update(np.asarray(table.unit), shown, rewards, expected)
            np.testing.assert_allclose(table.values, expected / expected.sum(), rtol=1e-4)

    def test_reward_spreads_to_similar_images(self):
        rng = np.random.default_rng(0)
        centers = np.eye(2, 64)
        pool = np.repeat(centers, 50, axis=0) + 0.03 * rng.normal(size=(100, 64))
        table = closed_loop.ValueTable(pool, self.settings)
        table.update([0, 1, 50, 51], [0.9, 0.9, 0.5, 0.5], None)
        good, bad, unseen = table.values[2:50], table.values[52:], [*range(2, 50), *range(52, 100)]
        self.assertGreater(good.min(), bad.max())
        share = np.mean([(table.sample(unseen, 4, rng) < 50).mean() for _ in range(500)])
        self.assertGreater(share, 0.8)
        table.settings = {**self.settings, "selection": "softmax"}  # the notebook's rule ignores the table
        share = np.mean([(table.sample(unseen, 4, rng) < 50).mean() for _ in range(2000)])
        self.assertAlmostEqual(share, 0.5, delta=0.03)

    def test_pool_scale_ignores_the_generated_images(self):
        """Two generated images (18, 19) that score high must not turn a good pool image into a bad one."""
        pool = np.eye(20, 24)  # no similarity: values change by the direct reward only
        gains = {}
        for scale in ("round", "pool"):
            table = closed_loop.ValueTable(pool, {**self.settings, "scale": scale})
            table.update([18, 19, 0, 1], [0.9, 0.8, 0.65, 0.4], [0.65, 0.4, 0.45, 0.7])
            gains[scale] = table.values[[0, 1, 18, 19]] / table.values[5]
        self.assertLess(gains["round"][0], 1)
        self.assertGreater(gains["pool"][0], 1)
        for scale in gains:
            self.assertLess(gains[scale][1], 1)
            self.assertGreater(gains[scale][2:].min(), 1)
        self.assertAlmostEqual(gains["pool"][2], gains["pool"][3])  # both above the pool's range: clipped to 1

    def test_new_images_start_at_the_mean(self):
        table = closed_loop.ValueTable(np.random.default_rng(0).normal(size=(20, 8)), self.settings)
        table.update([0, 1, 2], [0.5, 0.6, 0.9], None)
        mean = table.values.mean()
        table.extend(np.ones((2, 8)))
        np.testing.assert_allclose(table.values[-2:], mean)
        table.update([20, 21], [0.9, 0.5], None)
        self.assertAlmostEqual(table.values.sum(), 1)
        self.assertGreater(table.values[20], table.values[21])


class ClosedLoopTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def read(self, config, *job):
        return json.loads(closed_loop.job_path(config, job).read_text())

    def test_all_conditions_share_budget_and_first_images(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        config["conditions"] = {n: c for n, c in config["conditions"].items() if "generated" not in c}
        lookups = [n for n, c in config["conditions"].items() if c["kind"] in closed_loop.LOOKUP_KINDS]
        self.assertEqual(lookups, ["random_search", "value_search"])
        names = [n for n in config["conditions"] if n not in lookups]
        config["run_conditions"] = {"synthetic": [*lookups, *names], "real": ["random_search", "mindpilot"]}
        toy_low = np.random.default_rng(1).normal(size=(200, 5))
        with mock.patch.object(closed_loop.Subject, "pool_low", lambda self: toy_low):
            generator, = run_world(config, patch)
        firsts = set()
        for source, name in [("synthetic", n) for n in names] + [("real", "mindpilot")]:
            run = self.read(config, 1, source, name, 4, 0)
            records = run["records"]
            pool = [r["id"] for r in records if r["source"] == "pool"]
            self.assertEqual(len(records), 64, name)
            generated = 0 if name.startswith("screen_pool") else 18
            self.assertEqual(len(records) - len(pool), generated, name)
            self.assertEqual(len(set(pool)), len(pool), "a pool image was shown twice")
            self.assertNotIn(4, pool, "the target was in the pool")
            firsts.add(tuple(pool[:10]))
            reward = "clip" if name == "target_image" else "ss"
            np.testing.assert_allclose(run["best_so_far"][reward],
                                       np.maximum.accumulate([r[reward] for r in records]), atol=1e-6)
            images = list(closed_loop.job_path(config, (1, source, name, 4, 0)).with_suffix("").glob("*.jpg"))
            self.assertEqual(len(images), generated)
        self.assertEqual(len(firsts), 1)
        curves = [self.read(config, 1, "synthetic", name, 4, 0)["best_so_far"]["ss"] for name in lookups]
        self.assertEqual([len(curve) for curve in curves], [64, 64])
        self.assertEqual(curves[0][:10], curves[1][:10])
        # refine_steps=3: 4 samples per guided image, 1 without a pseudo-model
        late = 14 * 1 + 4 * 4  # 50 images are reached after round 7 (10 + 6 * 7 = 52), so rounds 9-10 are guided
        screened = 2 * 8 * 9  # two conditions with 8 unguided candidates in each of 9 rounds
        self.assertEqual(generator.samples, 18 * 4 * 12 + 18 * 4 + late + screened)

    def test_matched_feedback_differs_from_offline_only_after_the_first_batch(self):
        """offline and warm_update share the 46 pool images, the starts and the noise; only the GP is refitted."""
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        names = ["offline", "warm_update", "warm_loop"]
        config["run_conditions"] = {"synthetic": names}
        sizes, fit = [], GPSurrogate.fit

        def spy_fit(model, embeds, rewards):
            sizes.append(len(embeds))
            return fit(model, embeds, rewards)

        with mock.patch.object(GPSurrogate, "fit", spy_fit):
            run_world(config, patch)
        runs = {n: self.read(config, 1, "synthetic", n, 4, 0)["records"] for n in names}
        for name in names:
            self.assertEqual([r["source"] for r in runs[name]], ["pool"] * 46 + ["generated"] * 18)
            self.assertEqual([r["id"] for r in runs[name][:46]], [r["id"] for r in runs["offline"][:46]])
        ss = {n: [r["ss"] for r in runs[n]] for n in names}
        np.testing.assert_allclose(ss["offline"][:48], ss["warm_update"][:48], atol=1e-9)
        self.assertFalse(np.allclose(ss["offline"][48:], ss["warm_update"][48:]))
        self.assertEqual(sorted(sizes), sorted([46] + 2 * [46 + 2 * i for i in range(9)]))

    def test_long_runs_continue_the_short_ones(self):
        """The first 64 images of a long run are those of the short run; the open loop never refits the GP."""
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        pairs = {"open_long": "offline", "update_long": "warm_update"}
        config["run_conditions"] = {"synthetic": ["random_long", "random_search", "loop_long", *pairs, *pairs.values()]}
        run_world(config, patch)
        ss = {n: self.read(config, 1, "synthetic", n, 4, 0)["best_so_far"]["ss"]
              for n in config["run_conditions"]["synthetic"]}
        for name in ("random_long", "loop_long", *pairs):
            self.assertEqual(len(ss[name]), 146)
        for long_run, short_run in pairs.items():
            np.testing.assert_allclose(ss[long_run][:64], ss[short_run], atol=1e-9)
        records = self.read(config, 1, "synthetic", "loop_long", 4, 0)["records"]
        self.assertEqual([r["source"] for r in records], ["pool"] * 46 + ["generated"] * 100)
        self.assertTrue(all("heldout" in r for r in records))

    def test_generated_records_use_their_own_features(self):
        """The pool scores must equal scores recomputed from the pool index (no off-by-one)."""
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        with patch:
            brain = closed_loop.Subject(config, 1, "cpu")
            task = closed_loop.Task(brain, 4, "synthetic")
            image = Image.new("RGB", (8, 8))
            image.info["embed"] = torch.from_numpy(brain.pool_clip[17])
            generated = {**task.image_scores([image], brain.pool_clip[[17]]), **task.heldout_scores([image])}
        pool = task.pool_scores([17])
        for metric in closed_loop.METRICS:
            np.testing.assert_allclose(generated[metric], pool[metric], rtol=1e-5)
        self.assertAlmostEqual(task.pool_scores([4])["ss"][0], 1.0)
        self.assertEqual(task.pool_scores([4])["rank"][0], 1)
        self.assertEqual(task.pool_scores([4])["heldout_rank"][0], 1)

    def test_psd_target_uses_the_plain_cosine_of_the_spectra(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,), rounds=3)
        config["run_conditions"] = {"psd": ["random_search", "algorithm2"]}
        # Toy spectra: the same features as the toy generated images, so that both kinds share one space
        with mock.patch.object(closed_loop.Subject, "pool_psd", lambda self, role: self.pool[role]):
            run_world(config, patch)
        run = self.read(config, 1, "psd", "algorithm2", 4, 0)
        with np.load(train.pool_path(config, 1)) as pool:
            features = pool["search"]
        for record in (r for r in run["records"] if r["source"] == "pool"):
            a, b = features[record["id"]], features[4]
            self.assertAlmostEqual(record["ss"], float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), places=5)
        self.assertEqual(len(self.read(config, 1, "psd", "random_search", 4, 0)["best_so_far"]["ss"]), 22)

    def test_screened_loop_evaluates_only_the_images_the_gp_prefers(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        config["run_conditions"] = {"synthetic": ["random_search", "screen_pool_clip", "screen_clip"]}
        fitted, predict = [], closed_loop.ScreenGP.predict

        def record(model, x):
            fitted.append((len(model.x), len(x)))
            return predict(model, x)

        with mock.patch.object(closed_loop.ScreenGP, "predict", record):
            generators = run_world(config, patch)
        self.assertEqual(sum(g.samples for g in generators), 8 * 9)  # 8 candidates per round, no gradient steps
        self.assertIn((58, 8), fitted)  # the GP of the last round has seen the 58 evaluated images only
        for name, generated in (("screen_pool_clip", 0), ("screen_clip", 18)):
            run = self.read(config, 1, "synthetic", name, 4, 0)
            pool = [r["id"] for r in run["records"] if r["source"] == "pool"]
            self.assertEqual((len(run["records"]), len(run["records"]) - len(pool)), (64, generated))
            self.assertEqual(len(set(pool)), len(pool))
            self.assertNotIn(4, pool)
            self.assertTrue(all("heldout" in r for r in run["records"]))
        # The toy brain is linear in CLIP space, so the GP must beat a random search with the same first images
        random = self.read(config, 1, "synthetic", "random_search", 4, 0)["best_so_far"]["ss"]
        found = self.read(config, 1, "synthetic", "screen_pool_clip", 4, 0)["best_so_far"]["ss"]
        self.assertAlmostEqual(random[9], found[9], places=5)
        self.assertGreater(found[-1], random[-1])

    def test_long_ranking_runs_generate_after_the_same_pool_images(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        names = ["rank_long", "rank_long_clip", "rank_long_open", "evolution_long"]
        for name in names:
            config["conditions"][name]["generated"] = 20
        config["run_conditions"] = {"synthetic": ["random_pool", "open_long", *names]}
        toy_low, sizes, fit = np.random.default_rng(1).normal(size=(200, 5)), {}, closed_loop.ScreenGP.fit

        def spy_fit(model, x, rewards):
            sizes.setdefault(model, []).append(len(x))  # the key keeps the model alive: a freed id would be reused
            return fit(model, x, rewards)

        with mock.patch.object(closed_loop.Subject, "pool_low", lambda self: toy_low), \
                mock.patch.object(closed_loop.ScreenGP, "fit", spy_fit):
            run_world(config, patch)
        pool = [r["id"] for r in self.read(config, 1, "synthetic", "open_long", 4, 0)["records"][:46]]
        for name in names:
            records = self.read(config, 1, "synthetic", name, 4, 0)["records"]
            self.assertEqual([r["source"] for r in records], ["pool"] * 46 + ["generated"] * 20)
            self.assertEqual([r["id"] for r in records[:46]], pool)
            self.assertTrue(all("heldout" in r for r in records))
        grows, fixed = [46 + 2 * i for i in range(10)], [46] * 10
        self.assertEqual(sorted(sizes.values()), sorted([grows, grows, grows, fixed]))
        curve = self.read(config, 1, "synthetic", "random_pool", 4, 0)["best_so_far"]["ss"]
        self.assertEqual(len(curve), 199)  # every pool image except the target
        for name in names:  # all curves start from the same 46 images
            other = self.read(config, 1, "synthetic", name, 4, 0)["best_so_far"]["ss"]
            np.testing.assert_allclose(curve[:46], other[:46], atol=2e-6)

    def test_screen_gp_ignores_offset_and_scale_of_the_rewards(self):
        rng = np.random.default_rng(0)
        x, new, rewards = rng.normal(size=(30, 5)), rng.normal(size=(7, 5)), rng.normal(size=30)
        model = closed_loop.ScreenGP({"gp": GP}, "low", x)
        first = model.fit(x, rewards).predict(new)
        np.testing.assert_allclose(model.fit(x, 0.99 + 1e-3 * rewards).predict(new), first, rtol=1e-6)

    def test_low_level_statistics(self):
        column = np.arange(224)
        gray = np.full((224, 224, 3), 128, np.uint8)
        coarse, fine = (np.repeat(np.broadcast_to(127 + 100 * np.sin(2 * np.pi * f * column / 224), (224, 224))[..., None],
                                  3, axis=2).astype(np.uint8) for f in (4, 40))
        red = gray.copy()
        red[..., 1:] = 0
        light, contrast, high, edge, saturation = closed_loop.low_level(np.stack([gray, coarse, fine, red])).T
        self.assertAlmostEqual(light[0], 128 / 255, places=6)
        self.assertAlmostEqual(contrast[0], 0, places=6)
        self.assertGreater(high[2], high[1] + 3)
        self.assertGreater(edge[2], 3 * edge[1])
        np.testing.assert_allclose(saturation, [0, 0, 0, 128 / 255], atol=1e-6)

    def test_log_spectra_are_compared_after_removing_the_pool_average(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,), rounds=3)
        config["run_conditions"] = {"logpsd": ["screen_pool_clip"]}
        with mock.patch.object(closed_loop.Subject, "pool_psd", lambda self, role: np.exp(self.pool[role] / 50)):
            run_world(config, patch)
        with np.load(train.pool_path(config, 1)) as pool:
            features = pool["search"] / 50
        features = features - features.mean(0)
        for record in self.read(config, 1, "logpsd", "screen_pool_clip", 4, 0)["records"]:
            a, b = features[record["id"]], features[4]
            self.assertAlmostEqual(record["ss"], float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), places=4)

    @unittest.skipUnless(importlib.util.find_spec("mne"), "needs mne")
    def test_psd_features(self):
        """17 channels x 126 frequencies; the power of a sine sits at its own frequency."""
        eeg = np.random.default_rng(0).normal(size=(2, 17, 250)).astype(np.float32) * 0.01
        eeg[1, 3] += np.sin(2 * np.pi * 10 * np.arange(250) / 250)
        spectra = common.psd_features(eeg).reshape(2, 17, 126)
        self.assertAlmostEqual(int(spectra[1, 3].argmax()), 10, delta=2)
        self.assertGreater(spectra[1, 3].max(), 100 * spectra[0].max())

    def test_value_table_covers_generated_images_and_never_the_target(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        config["run_conditions"] = {"synthetic": ["value_evolution_poolref"]}
        calls, sample = [], closed_loop.ValueTable.sample

        def spy(table, candidates, size, rng):
            calls.append((list(candidates), list(sample(table, candidates, size, rng)), len(table.values)))
            return np.array(calls[-1][1])

        with mock.patch.object(closed_loop.ValueTable, "sample", spy):
            run_world(config, patch)
        parents, shown = calls[::2], calls[1::2]
        self.assertEqual([len(c[0]) for c in parents], [10 + 6 * i for i in range(9)])
        self.assertEqual([c[2] for c in parents], [200 + 2 * i for i in range(9)])
        self.assertTrue(any(i >= 200 for c in parents for i in c[1]), "no generated image became a parent")
        self.assertFalse(any(4 in c[0] for c in calls))
        records = self.read(config, 1, "synthetic", "value_evolution_poolref", 4, 0)["records"]
        self.assertEqual([r["id"] for r in records if r["source"] == "pool"][10:], [i for c in shown for i in c[1]])

    def test_algorithm2_updates_every_round_with_its_parents(self):
        """Each round scores children, neighbours and parents; every reward belongs to the image it is given for."""
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        config["run_conditions"] = {"synthetic": ["algorithm2"]}
        updates, parents, update, sample = [], [], closed_loop.PaperTable.update, closed_loop.PaperTable.sample

        def spy_update(table, indices, rewards):
            updates.append((list(indices), list(rewards), len(table)))
            return update(table, indices, rewards)

        def spy_sample(table, size, candidates=None, rng=None):
            parents.append((sample(table, size, candidates, rng), list(candidates)))
            return parents[-1][0]

        with mock.patch.object(closed_loop.PaperTable, "update", spy_update), \
                mock.patch.object(closed_loop.PaperTable, "sample", spy_sample):
            run_world(config, patch)
        records = self.read(config, 1, "synthetic", "algorithm2", 4, 0)["records"]
        reward = {r["id"] + (200 if r["source"] == "generated" else 0): r["ss"] for r in records}
        self.assertEqual([len(u[0]) for u in updates], [10] + [2 + 4 + 4] * 9)
        self.assertEqual([u[2] for u in updates], [200 + 2 * i for i in range(10)])
        self.assertEqual([len(c) for _, c in parents], [10 + 6 * i for i in range(9)])
        for (indices, rewards, _), (chosen, _) in zip(updates[1:], parents):
            self.assertEqual(indices[-4:], chosen)
            np.testing.assert_allclose(rewards, [reward[i] for i in indices], atol=1e-6)
        self.assertTrue(any(i >= 200 for chosen, _ in parents for i in chosen), "no generated image became a parent")

    def test_lookup_conditions_need_no_generator(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,))
        config["run_conditions"] = {"synthetic": ["random_search", "value_search"]}
        self.assertEqual(run_world(config, patch), [])

    def test_resume_and_changed_settings(self):
        config, patch = make_world(self.folder.name, targets=(4,), seeds=(0,), rounds=3)
        config["run_conditions"] = {"synthetic": ["random_search", "evolution"]}
        run_world(config, patch)
        path = closed_loop.job_path(config, (1, "synthetic", "evolution", 4, 0))
        first, stamp = path.read_text(), path.stat().st_mtime_ns
        self.assertEqual(run_world(config, patch), [])
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        path.unlink()
        run_world(config, patch)
        a, b = json.loads(first), json.loads(path.read_text())
        a.pop("seconds"), b.pop("seconds")
        self.assertEqual(a, b, "a repeated run must give the same result")
        config["loop"]["parents"] = 5
        with self.assertRaisesRegex(RuntimeError, "other settings"):
            run_world(config, patch)

    def test_models_of_the_previous_subject_are_released(self):
        """Two subjects at once do not fit on one GPU."""
        config, patch = make_world(self.folder.name, subjects=(1, 2, 3), targets=(4,), seeds=(0,), rounds=3)
        config["run_conditions"] = {"synthetic": ["random_search", "mindpilot"]}
        alive, create = [], closed_loop.Subject.__init__

        def spy(brain, *args):
            self.assertEqual([old().subject for old in alive if old() is not None], [])
            alive.append(weakref.ref(brain))
            create(brain, *args)

        with mock.patch.object(closed_loop.Subject, "__init__", spy):
            run_world(config, patch)
        self.assertEqual(len(alive), 3)

    def test_shards_cover_every_job_once(self):
        config, _ = make_world(self.folder.name, mode="main", subjects=range(1, 11))
        jobs = closed_loop.list_jobs(config)
        for count in (1, 5, 8):
            shards = [closed_loop.shard_jobs(jobs, i, count) for i in range(count)]
            self.assertEqual(sorted(job for shard in shards for job in shard), sorted(jobs))
            for name in ("mindpilot", "random_search"):
                sizes = [sum(job[2] == name for job in shard) for shard in shards]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(len(set(jobs)), len(jobs))

    def test_summary(self):
        config, patch = make_world(self.folder.name, "main", (1, 2, 3, 4, 5, 6), targets=(4, 6), seeds=(0,), rounds=4)
        del config["run_conditions"]["real"], config["run_conditions"]["psd"]
        run_world(config, patch)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            summarize.summarize(config)
        out = common.run_dir(config) / "summary"
        for name in ("models.csv", "mean_per_round.csv", "final_synthetic.csv", "comparisons_synthetic.csv",
                     "closed_loop_synthetic.pdf", "closed_loop_synthetic.png", "summary.txt"):
            self.assertGreater((out / name).stat().st_size, 0, name)
        self.assertIn("algorithm2 - evolution", printed.getvalue())
        closed_loop.job_path(config, (3, "synthetic", "evolution", 6, 0)).unlink()
        with self.assertRaisesRegex(RuntimeError, "1 of 72 runs are missing"):
            summarize.summarize(config)
        results, _, _, missing = summarize.load_results(config, allow_missing=True)
        self.assertEqual((missing, results["synthetic"]["mindpilot"]["ss"].shape[:2]), (1, (6, 1)))


    def test_summary_of_long_runs(self):
        """Runs of different lengths, and other targets for every subject."""
        config, patch = make_world(self.folder.name, "psd_long", (1, 2), targets=range(4, 14), seeds=(0,))
        names = ["rank_long", "evolution_long", "random_pool"]
        config["run_conditions"] = {"synthetic": names}
        for name in names[:2]:
            config["conditions"][name]["generated"] = 160
        toy_low = np.random.default_rng(1).normal(size=(200, 5))
        with mock.patch.object(closed_loop.Subject, "pool_low", lambda self: toy_low):
            run_world(config, patch)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            summarize.summarize(config)
        self.assertIn("rank_long - random_pool", printed.getvalue())
        self.assertGreater((common.run_dir(config) / "summary/closed_loop_synthetic.pdf").stat().st_size, 0)
        shapes = {n: a["ss"].shape for n, a in summarize.load_results(config)[0]["synthetic"].items()}
        self.assertEqual(shapes, {"rank_long": (2, 3, 206), "evolution_long": (2, 3, 206), "random_pool": (2, 3, 199)})
        curves = np.arange(6.0).reshape(1, 2, 3)
        np.testing.assert_array_equal(summarize.extend(curves, 5)[0], [[0, 1, 2, 2, 2], [3, 4, 5, 5, 5]])

    def test_summary_without_random_search(self):
        config, patch = make_world(self.folder.name, "eq3", targets=(4, 6), seeds=(0,), rounds=3)
        run_world(config, patch)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            summarize.summarize(config)
        self.assertIn("algorithm2_std", printed.getvalue())

    def test_pilot_summary(self):
        config, patch = make_world(self.folder.name, seeds=(0,), rounds=3)
        run_world(config, patch)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            summarize.summarize(config)
        for a, b in config["comparisons"]:
            self.assertRegex(printed.getvalue(), rf"ss +{a} - {b}: .*Holm")
        self.assertIn("mindpilot_late_gp - random_search", printed.getvalue())


class LinearEncoderTest(unittest.TestCase):
    def check(self, cache_bytes):
        """Training and new images must get the predictions of the scikit-learn pipeline behind Table 1."""
        from sklearn.decomposition import KernelPCA
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import StandardScaler

        rng = np.random.default_rng(0)
        coarse = rng.integers(0, 256, size=(70, 7, 7, 3), dtype=np.uint8)
        images = np.repeat(np.repeat(coarse, 32, axis=1), 32, axis=2)
        train, new = np.r_[0:25, 30:60], np.r_[25:30, 60:70]
        eeg = rng.normal(size=(len(train), 40))
        torch.manual_seed(0)
        network = linear_encoder.load_backbone("alexnet", None, "cpu")
        settings = {"n_components": 20, "degree": 4}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(linear_encoder, "GPU_CACHE_BYTES", cache_bytes):
            share = linear_encoder.fit_basis(network, images, rng.permutation(train), folder, settings, "cpu", 16, 1e6)
            basis = torch.load(linear_encoder.basis_files(folder)[1], weights_only=True)
            regression = linear_encoder.fit_regression(basis, eeg)
            encoder = linear_encoder.LinearEncoder(network, folder, regression, "cpu")
            self.assertEqual(encoder.cache is None, cache_bytes == 0)
            again = linear_encoder.LinearEncoder(network, folder, regression, "cpu")
            self.assertIs(again.cache, encoder.cache, "every copy would take another 7 GB")
            encoder.rows = 7
            predicted = encoder(common.normalize_images(images, "cpu")).numpy()
        fitted = regression["intercept"] + linear_encoder.training_components(basis) @ regression["beta"]
        features = linear_encoder.layer_features(network, common.normalize_images(images, "cpu")).numpy()
        self.assertEqual(features.shape[1], 205672)
        scaler = StandardScaler().fit(features[train].astype(np.float64))
        pca = KernelPCA(n_components=20, kernel="poly", degree=4).fit(scaler.transform(features[train]))
        model = LinearRegression().fit(pca.transform(scaler.transform(features[train])), eeg)
        expected = model.predict(pca.transform(scaler.transform(features)))
        np.testing.assert_allclose(predicted, expected, atol=5e-3)
        np.testing.assert_allclose(fitted.numpy(), expected[train], atol=5e-3)
        self.assertGreater(expected[new].std(0).mean(), 0.1)  # the new images are not all predicted alike
        self.assertTrue(0 < share < 1)

    def test_matches_scikit_learn(self):
        self.check(cache_bytes=8e9)

    def test_matches_scikit_learn_when_streaming(self):
        self.check(cache_bytes=0)

    def test_local_copy_of_the_features(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as cache:
            original, copy = Path(folder) / "resnet50/features.npy", Path(cache) / "resnet50/features.npy"
            for path in (original, copy):
                path.parent.mkdir()
            original.write_bytes(b"12345678")
            with mock.patch.dict(os.environ, {"MINDPILOT_FEATURE_CACHE": cache}):
                self.assertEqual(linear_encoder.local_copy(original.parent), original)
                copy.write_bytes(b"1234")
                with self.assertRaises(ValueError):
                    linear_encoder.local_copy(original.parent)
                copy.write_bytes(b"12345678")
                self.assertEqual(linear_encoder.local_copy(original.parent), copy)
            with mock.patch.dict(os.environ):
                os.environ.pop("MINDPILOT_FEATURE_CACHE", None)
                self.assertEqual(linear_encoder.local_copy(original.parent), original)

    def test_loads_next_to_another_common_module(self):
        """experiments/table_a4/common.py is imported first there and must not be taken for the one of this folder."""
        code = ("import sys, types; other = types.ModuleType('common'); other.ROOT = '/other'; "
                "sys.modules['common'] = other; sys.path.append(sys.argv[1]); import linear_encoder; "
                "linear_encoder.load_backbone('alexnet', None, 'cpu')")
        subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(HERE.parent)], check=True)

    def test_fingerprint_covers_the_linear_encoder_only_when_used(self):
        with tempfile.TemporaryDirectory() as folder:
            config, _ = make_world(folder)
            for dnns, changes in ((("alexnet_linear", "resnet50"), True), (("alexnet", "resnet50"), False)):
                config["encoders"] = dict(zip(("search", "heldout"), dnns))
                config["linear_encoder"]["n_components"] = 1000
                before = common.fingerprint(config, "mindpilot")
                config["linear_encoder"]["n_components"] = 500
                self.assertEqual(before != common.fingerprint(config, "mindpilot"), changes)


class EstimatorsTest(unittest.TestCase):
    """Surrogates of estimators.py: gradients match finite differences, and steps have the length of the GP step."""

    def test_gradients(self):
        import estimators
        from generator import GPSurrogate

        rng = torch.Generator().manual_seed(0)
        embeds = torch.randn(40, 64, generator=rng)
        weights = torch.randn(64, generator=rng)
        rewards = 0.7 + 0.01 * (embeds @ weights) / weights.norm()
        cost = -100 * rewards.double()
        gp = GPSurrogate({"reward_scale": 100, "noise": 1e-4, "outputscale": 0.7, "lengthscale": 32.0}).fit(embeds, rewards)
        x, d = torch.randn(1, 64, generator=rng), torch.randn(1, 64, generator=rng)
        for name, surrogate in (("linear", estimators.LinearSurrogate().fit(embeds, cost)),
                                ("mlp", estimators.MLPSurrogate().fit(embeds, cost))):
            expected = float((surrogate.predict(x + 1e-2 * d) - surrogate.predict(x - 1e-2 * d))[0]) / 2e-2
            self.assertAlmostEqual(float((surrogate.gradient(x) * d).sum()), expected, delta=0.05 * abs(expected) + 1e-3)
            step = estimators.direction(name, surrogate, gp, x)
            self.assertAlmostEqual(float(step.norm()), float(gp.gradient(x).norm()), places=5)
            cosine = torch.nn.functional.cosine_similarity(-surrogate.gradient(x), weights[None])
            self.assertGreater(float(cosine), 0.3)  # going down in cost means going up in reward


class InteractiveSearchTest(unittest.TestCase):
    @staticmethod
    def world(images=60, targets=3):
        rng = np.random.default_rng(0)
        data = {key: rng.random((targets, images)) for key in ("search", "heldout", "clip")}
        return {**data, "targets": np.arange(targets), "category": np.arange(images) // 12, "embeds": rng.normal(size=(images, 16))}

    def test_draws(self):
        data = self.world()
        runs = {rule: interactive_search.search(rule, data, 2, (1, 0), 6) for rule in interactive_search.RULES}
        for run in runs.values():  # 6 rounds of 10 images show the whole pool once
            self.assertTrue((np.diff(run[:, 0]) >= 0).all())
            self.assertAlmostEqual(run[-1, 0], data["search"][2].max())
            self.assertAlmostEqual(run[-1, 1], data["heldout"][2, data["search"][2].argmax()])
            self.assertAlmostEqual(run[:, 3].mean(), data["search"][2].mean())
            self.assertEqual(run[-1, 4], 12)  # all images of the target's category
            self.assertEqual(run[0, 0], runs["random"][0, 0])
        other = interactive_search.search("random", data, 2, (2, 0), 6)
        self.assertNotEqual(other[0, 3], runs["random"][0, 3], "subjects share their draws")

    def test_search_follows_the_scores_only_when_they_are_standardized(self):
        data = self.world(images=200, targets=1)
        center = np.random.default_rng(1).normal(size=16)
        data["embeds"][:20] = center + 0.2 * data["embeds"][:20]
        data["search"][0, :20] += 1  # similar images are good images
        found = {rule: np.mean([(interactive_search.search(rule, data, 0, (1, s), 5)[:, 3]).mean() for s in range(40)])
                 for rule in interactive_search.RULES}
        self.assertGreater(found["algorithm1"], found["random"] + 0.05)
        self.assertLess(abs(found["algorithm1_raw"] - found["random"]), 0.03)

    def test_pools(self):
        pools = interactive_search.pools()
        self.assertEqual(pools.shape, (4, 50))
        self.assertEqual(sorted(pools.ravel()), list(range(200)))
        with tempfile.TemporaryDirectory() as folder:
            for concept, count in (("cat", 14), ("dog", 12)):
                (Path(folder) / concept).mkdir()
                for i in range(count):
                    (Path(folder) / concept / f"{concept}_{i:02d}.jpg").touch()
            files, category = interactive_search.choose_images(
                ["test_images/00001_cat/cat_03.jpg", "test_images/00002_dog/dog_05.jpg"], Path(folder), np.random.default_rng(0))
        self.assertEqual(np.bincount(category).tolist(), [12, 11])
        self.assertFalse({"cat/cat_03.jpg", "dog/dog_05.jpg"} & set(files))


class PsdAnalysisTest(unittest.TestCase):
    def test_prediction_needs_an_input_that_is_related_to_the_scores(self):
        rng = np.random.default_rng(0)
        related, unrelated = rng.normal(size=(2, 200, 2))
        scores = np.exp(-psd_analysis.squared_distance(related))
        good, bad = (psd_analysis.prediction(scores, np.exp(-psd_analysis.squared_distance(x)), 0.1)
                     for x in (related, unrelated))
        self.assertGreater(good, 0.8)
        self.assertLess(abs(bad), 0.2)

    def test_agreement_ignores_the_similarity_of_an_image_with_itself(self):
        a = psd_analysis.cosine(np.random.default_rng(1).normal(size=(200, 5)))
        b = a.copy()
        np.fill_diagonal(b, 50)
        self.assertAlmostEqual(psd_analysis.agreement(a, b), 1)


class ConfigTest(unittest.TestCase):
    def test_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = Path(folder) / "paths.json"
            paths.write_text(json.dumps({"output_dir": folder}))
            modes = {m: common.load_config(m, paths_path=paths) for m in ("smoke", "pilot", "psd_pilot", "main", "eq3", "screen",
                                                                     "screen_sem", "warm", "long", "psd_long",
                                                                     "psd_long_controls", "turbo")}
        self.assertFalse(set(modes["pilot"]["targets"]) & set(modes["main"]["targets"]))
        self.assertFalse(set(modes["psd_pilot"]["targets"]) & set(modes["main"]["targets"]))
        self.assertEqual(closed_loop.budget(modes["main"]), (64, 18))
        for config in modes.values():
            for names in config["run_conditions"].values():
                self.assertLessEqual(set(names), set(config["conditions"]))
                self.assertLessEqual(set(names), set(summarize.LABELS))
        pilot = modes["pilot"]
        used = {name for pair in pilot["comparisons"] for name in pair} | set(pilot["figure"])
        self.assertLessEqual(used, set(pilot["run_conditions"]["synthetic"]))
        self.assertEqual(common.model_dir(modes["pilot"]), common.model_dir(modes["main"]))
        self.assertNotEqual(common.model_dir(modes["smoke"]), common.model_dir(modes["main"]))
        for name in ("psd_long", "psd_long_controls"):
            chosen = [closed_loop.subject_targets(modes[name], subject) for subject in range(1, 11)]
            self.assertEqual(chosen[0], [30, 90, 174])  # as in the runs of the paper
            self.assertEqual(sorted(sum(chosen, [])), sorted(3 * modes[name]["targets"]))
        self.assertEqual(modes["eq3"]["generator"]["num_inference_steps"], 8)
        self.assertNotIn("backbone", modes["eq3"]["generator"])  # a new key would invalidate the finished runs
        turbo, eq3 = ({k: v for k, v in modes[m].items() if k not in ("mode", "generator")} for m in ("turbo", "eq3"))
        self.assertEqual(turbo, eq3)
        self.assertNotEqual(*(common.fingerprint(modes[m], "algorithm2_std") for m in ("turbo", "eq3")))


class StatisticsTest(unittest.TestCase):
    def test_sign_flip(self):
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(summarize.sign_flip_p(np.arange(1, 11), rng), 2 / 1024)
        self.assertEqual(summarize.sign_flip_p([1, -1, 1, -1], rng), 1.0)
        self.assertAlmostEqual(summarize.sign_flip_p(rng.normal(0.4, 1, 30), rng, 20000), 0.03, delta=0.05)

    def test_holm(self):
        np.testing.assert_allclose(summarize.holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02])

    def test_bootstrap(self):
        grid = np.random.default_rng(0).normal(1, 0.1, size=(10, 10, 3))
        low, high = summarize.bootstrap_ci(grid, np.random.default_rng(1), 500)
        self.assertEqual(low.shape, (3,))
        self.assertTrue(((low < grid.mean((0, 1))) & (grid.mean((0, 1)) < high)).all())


class TwoWayTest(unittest.TestCase):
    def test_share_of_the_other_photos_that_are_less_similar(self):
        self.assertEqual(two_way.two_way(np.array([0.1, 0.5, 0.9, 0.2]), 1), 2 / 3)

    def test_inner_product_of_standardized_rows_is_the_correlation(self):
        embeds = np.random.default_rng(0).normal(size=(4, 16)) + 3
        rows = two_way.standardize(embeds)
        np.testing.assert_allclose(rows @ rows.T, np.corrcoef(embeds), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
