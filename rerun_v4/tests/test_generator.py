"""Runs the real SDXL + IP-Adapter pipeline code with tiny random weights (CPU, a few seconds)."""

import importlib.util
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402,F401  (adds model/ to the path)
from generator import GPSurrogate, SDXLGenerator  # noqa: E402

GP = {"noise": 1e-4, "lengthscale": 32.0, "outputscale": 0.6931471805599453, "reward_scale": 100.0}


def tiny_pipeline(folder):
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from extended_diffusers import ExtendedStableDiffusionXLPipeline
    from safetensors.torch import save_file

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=8, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 1), projection_class_embeddings_input_dim=80,
        cross_attention_dim=64)
    vae = AutoencoderKL(
        block_out_channels=[32, 64], in_channels=3, out_channels=3, latent_channels=4, sample_size=16,
        down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2)
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                              clip_sample=False, set_alpha_to_one=False, timestep_spacing="trailing", steps_offset=1)
    pipe = ExtendedStableDiffusionXLPipeline(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=None,
                                             tokenizer_2=None, unet=unet, scheduler=scheduler, add_watermarker=False)
    # An IP-Adapter checkpoint in the layout of ip-adapter_sdxl_vit-h.safetensors: 1024 -> 4 tokens
    state = {"image_proj.proj.weight": torch.randn(4 * 64, 1024) * 0.1, "image_proj.proj.bias": torch.zeros(4 * 64),
             "image_proj.norm.weight": torch.ones(64), "image_proj.norm.bias": torch.zeros(64)}
    index = 1
    for name, processor in unet.attn_processors.items():
        if name.endswith("attn2.processor"):
            hidden = unet.get_submodule(name.removesuffix(".processor")).to_q.in_features
            state[f"ip_adapter.{index}.to_k_ip.weight"] = torch.randn(hidden, 64) * 0.5
            state[f"ip_adapter.{index}.to_v_ip.weight"] = torch.randn(hidden, 64) * 0.5
            index += 2
    save_file(state, str(Path(folder) / "adapter.safetensors"))
    pipe.load_ip_adapter(folder, subfolder="", weight_name="adapter.safetensors", image_encoder_folder=None)
    pipe.set_ip_adapter_scale(0.5)
    return pipe, (torch.zeros(1, 77, 64), torch.zeros(1, 32))


class TinyClip:
    def __init__(self):
        self.projection = torch.randn(3 * 16 * 16, 1024, generator=torch.Generator().manual_seed(1))

    def images(self, images):
        pixels = torch.stack([torch.from_numpy(np.array(i)).float().flatten() / 255 - 0.5 for i in images])
        return pixels @ self.projection


@unittest.skipIf(importlib.util.find_spec("diffusers") is None, "diffusers is not installed")
class GeneratorTest(unittest.TestCase):
    def test_embedding_controls_the_image_and_runs_are_repeatable(self):
        settings = {"generator": {"num_inference_steps": 8, "ip_adapter_scale": 0.5, "refine_steps": 3,
                                  "step_size": 30.0, "step_decay": 0.1}}
        with tempfile.TemporaryDirectory() as folder:
            pipe, prompt = tiny_pipeline(folder)
        generator = SDXLGenerator(settings, TinyClip(), "cpu", pipe=pipe, prompt=prompt)
        a, b = torch.randn(2, 1, 1024, generator=torch.Generator().manual_seed(2))

        def pixels(embed, surrogate=None, seed=0):
            return np.asarray(generator.generate(embed, surrogate, seed)).astype(int)

        base = pixels(a)
        self.assertEqual(base.shape, (16, 16, 3))
        np.testing.assert_array_equal(base, pixels(a))
        self.assertGreater(np.abs(base - pixels(b)).max(), 0, "the embedding does not change the image")
        self.assertGreater(np.abs(base - pixels(a, seed=1)).max(), 0, "the seed does not change the image")
        surrogate = GPSurrogate(GP, center=True).fit(torch.randn(12, 1024), np.linspace(0.6, 0.9, 12))
        guided = pixels(a, surrogate)
        self.assertGreater(np.abs(base - guided).max(), 0, "guidance does not change the image")

    def test_sampler_is_the_one_of_sdxl_turbo(self):
        """DDIM with eta 1 and trailing steps takes the same steps as the Euler ancestral sampler of SDXL-Turbo."""
        from diffusers import DDIMScheduler, EulerAncestralDiscreteScheduler
        betas = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", timestep_spacing="trailing",
                     steps_offset=1)
        ddim = DDIMScheduler(clip_sample=False, set_alpha_to_one=False, **betas)
        euler = EulerAncestralDiscreteScheduler(**betas)
        rng = torch.Generator().manual_seed(0)
        noise = torch.randn(5, 1, 4, 8, 8, generator=rng, dtype=torch.float64)
        predicted = torch.randn(4, 1, 4, 8, 8, generator=rng, dtype=torch.float64)
        ddim.set_timesteps(4)
        euler.set_timesteps(4)
        np.testing.assert_allclose(ddim.timesteps, euler.timesteps)
        x, y = noise[0], noise[0] * (euler.sigmas[0] ** 2 + 1) ** 0.5
        for i, t in enumerate(ddim.timesteps[:-1]):  # the last step of DDIM keeps a trace of noise
            x = ddim.step(predicted[i], t, x, eta=1.0, variance_noise=noise[i + 1]).prev_sample
            with unittest.mock.patch("diffusers.schedulers.scheduling_euler_ancestral_discrete.randn_tensor",
                                     return_value=noise[i + 1]):
                y = euler.step(predicted[i], euler.timesteps[i], y).prev_sample
            np.testing.assert_allclose(x, y / (euler.sigmas[i + 1] ** 2 + 1) ** 0.5, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
