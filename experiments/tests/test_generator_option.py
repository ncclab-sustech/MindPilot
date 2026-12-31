"""Choice between SDXL-Lightning and SDXL-Turbo. Downloads nothing."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@unittest.skipIf(importlib.util.find_spec("diffusers") is None, "diffusers is not installed")
class GeneratorOptionTest(unittest.TestCase):
    def test_steps(self):
        from model.custom_pipeline_low_level import generator_steps
        self.assertEqual(generator_steps(), 8)  # the setting of the paper
        self.assertEqual(generator_steps("turbo"), 4)
        self.assertEqual(generator_steps("turbo", "1"), 1)  # settings from the environment are text
        for backbone, steps in (("turbo", 8), ("lightning", 4), ("sdxl", None)):
            with self.assertRaises(ValueError):
                generator_steps(backbone, steps)

    def test_weights(self):
        from model.custom_pipeline_low_level import load_unet
        for backbone, model, lightning in (("lightning", "stabilityai/stable-diffusion-xl-base-1.0", True),
                                           ("turbo", "stabilityai/sdxl-turbo", False)):
            with mock.patch("diffusers.UNet2DConditionModel.from_pretrained") as pretrained, \
                    mock.patch("huggingface_hub.hf_hub_download") as download, \
                    mock.patch("safetensors.torch.load_file"):
                unet = load_unet(backbone)
            self.assertEqual(pretrained.call_args.args, (model,))
            self.assertEqual(download.called, lightning)
            self.assertEqual(unet.load_state_dict.called, lightning)


if __name__ == "__main__":
    unittest.main()
