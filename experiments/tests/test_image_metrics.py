"""Run with: python -m unittest discover experiments/tests"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_metrics
from image_metrics import Images, chance_level, compare, image_paths, random_search


def small(x):
    return x[:, :, ::25, ::25]


class ImageMetricsTest(unittest.TestCase):
    """Without weights: small copies of the images take the place of the network features."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        for i in range(6):
            image = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).resize((120, 120))
            image.save(Path(cls.folder.name) / f"{i:02d}.png")
        cls.images = Images(image_paths(cls.folder.name), {"CLIP": small, "SwAV": small}, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_identical_images(self):
        scores = compare(self.images, np.arange(6), self.images, np.arange(6))
        for name, value in (("PixCorr", 1), ("SSIM", 1), ("CLIP", 1), ("SwAV", 0)):
            np.testing.assert_allclose(scores[name], value, atol=1e-4, err_msg=name)

    def test_two_way_identification_counts_the_other_targets(self):
        r = np.corrcoef(self.images.features["CLIP"])
        score = compare(self.images, [2], self.images, [4])["CLIP"][0]
        self.assertAlmostEqual(score, np.mean([r[k, 4] < r[2, 4] for k in range(6) if k != 2]))

    def test_chance_level_never_shows_the_target(self):
        for name, values in chance_level(self.images).items():
            self.assertEqual(values.shape, (6,))
            self.assertTrue((values > 0.01).all() if name == "SwAV" else (values < 0.99).all(), name)

    def test_random_search_returns_the_image_with_the_highest_similarity(self):
        similarity = np.tile(np.arange(6.0), (6, 1))  # image 5 is the best one, for target 5 it is image 4
        with mock.patch.multiple(image_metrics, BUDGET=5, DRAWS=3):
            scores = random_search(self.images, similarity)
        expected = compare(self.images, np.arange(6), self.images, [5, 5, 5, 5, 5, 4])
        for name in scores:
            np.testing.assert_allclose(scores[name], expected[name], atol=1e-6, err_msg=name)

    def test_generation_runs_are_read_in_the_order_of_time(self):
        with tempfile.TemporaryDirectory() as folder:
            for time in ("20270102_090000", "20270101_120000"):
                (Path(folder) / time / "exp1").mkdir(parents=True)
                (Path(folder) / time / "exp1" / "best_reward.png").touch()
            self.assertEqual([p.parts[-3] for p in image_paths(folder)], ["20270101_120000", "20270102_090000"])


if __name__ == "__main__":
    unittest.main()
