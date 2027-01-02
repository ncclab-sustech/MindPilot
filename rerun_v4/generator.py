"""SDXL-Lightning (or SDXL-Turbo) with IP-Adapter, and the pseudo-target guidance of the paper."""

import json
from pathlib import Path

import numpy as np
import torch


class GPSurrogate:
    """GP mean and its gradient in closed form, as in the section on heuristic generation of the paper.

    Same constants as model/pseudo_target_model.py (zero prior mean, RBF kernel with lengthscale
    sqrt(1024), outputscale log 2, noise 1e-4), without the gpytorch dependency.

    center=True subtracts the mean cost first. All costs are negative, so with a zero prior mean the
    first gradient step mostly points to the mean of the evaluated images. That raises the similarity
    to any target, not to this target in particular: read SS together with the target rank.

    standardize=True rescales the rewards to mean 0 and SD REWARD_SD first. PSD similarities are all close
    to 1 (SD 0.009), so without it the gradient is almost the one for constant rewards (cosine 0.97).
    """

    REWARD_SD = 0.1  # SD of the SS over the pool images; keeps the step size of the semantic target

    def __init__(self, settings, center=False, standardize=False):
        self.settings, self.center, self.standardize = settings, center, standardize

    def fit(self, embeds, rewards):
        self.z = embeds.double()
        if self.standardize:
            rewards = np.asarray(rewards, dtype=np.float64)
            rewards = self.REWARD_SD * (rewards - rewards.mean()) / max(rewards.std(), 1e-12)
        cost = -self.settings["reward_scale"] * torch.as_tensor(rewards, dtype=torch.float64, device=self.z.device)
        self.mean = cost.mean() if self.center else torch.zeros((), dtype=torch.float64, device=self.z.device)
        gram = self._kernel(self.z)
        gram += self.settings["noise"] * torch.eye(len(self.z), dtype=torch.float64, device=self.z.device)
        self.weights = torch.linalg.solve(gram, cost - self.mean)
        return self

    def _kernel(self, x):
        distance = torch.cdist(x, self.z, compute_mode="donot_use_mm_for_euclid_dist") ** 2
        return self.settings["outputscale"] * torch.exp(-distance / (2 * self.settings["lengthscale"] ** 2))

    def predict(self, x):
        return self.mean + self._kernel(x.double()) @ self.weights

    def gradient(self, x):
        """d mean / d x for every row of x."""
        coefficient = self._kernel(x.double()) * self.weights
        gradient = coefficient @ self.z - coefficient.sum(1, keepdim=True) * x.double()
        return (gradient / self.settings["lengthscale"] ** 2).to(x.dtype)


SAMPLE_SIZE = {"lightning": 128, "turbo": 64}  # of the latents; images are 8 times larger


class SDXLGenerator:
    """Images from CLIP embeddings. clip must provide images(list of PIL images) -> embeddings."""

    def __init__(self, config, clip, device, pipe=None, prompt=None):
        self.settings, self.clip, self.device = config["generator"], clip, device
        if pipe is None:
            pipe, prompt = load_pipeline(config["paths"], self.settings["ip_adapter_scale"], device,
                                         backbone=self.settings.get("backbone", "lightning"))
        self.pipe, self.prompt = pipe, prompt
        self.pipe.set_progress_bar_config(disable=True)
        self.dtype = pipe.unet.dtype

    @torch.no_grad()
    def sample(self, embed, noise):
        """One image from one embedding (1, 1024); noise fixes every random draw of the sampler."""
        noise = noise.to(self.device, self.dtype)
        latents = self.pipe(
            prompt_embeds=self.prompt[0], pooled_prompt_embeds=self.prompt[1],
            ip_adapter_image_embeds=[embed.unsqueeze(1).to(self.device, self.dtype)],
            latents=noise[0], given_noise=noise[1:], output_type="latent",
            num_inference_steps=self.settings["num_inference_steps"], guidance_scale=0.0, eta=1.0).images
        vae = self.pipe.vae
        pixels = vae.decode(latents.to(vae.dtype) / vae.config.scaling_factor, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(pixels.float())[0]

    def generate(self, start, surrogate, seed):
        """Generate from start; with a surrogate, first refine it by gradient steps on the GP mean.

        Each refinement step embeds the current image (z_K) and takes one gradient step on the GP
        mean. The intermediate images are never shown to the simulated brain, so they do not count
        as evaluations.
        """
        steps = self.settings["num_inference_steps"]
        config = self.pipe.unet.config
        noise = torch.randn(steps + 1, 1, config.in_channels, config.sample_size, config.sample_size,
                            generator=torch.Generator("cpu").manual_seed(seed))
        embed = start
        if surrogate is not None:
            for step in range(self.settings["refine_steps"]):
                current = self.clip.images([self.sample(embed, noise)])
                size = self.settings["step_size"] / (1 + self.settings["step_decay"] * step)
                embed = current - size * surrogate.gradient(current)
        return self.sample(embed, noise)


def load_pipeline(paths, ip_adapter_scale, device, dtype=torch.bfloat16, backbone="lightning"):
    """All weights come from local files. Returns the pipeline and the embedding of the empty prompt."""
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from extended_diffusers import ExtendedStableDiffusionXLPipeline
    from safetensors.torch import load_file

    base = paths["sdxl_dir"]
    settings = json.loads((Path(base) / "unet/config.json").read_text())
    settings["sample_size"] = SAMPLE_SIZE[backbone]
    unet = UNet2DConditionModel.from_config(settings).to(dtype)
    unet.load_state_dict(load_file(paths[f"{backbone}_unet"]))
    if paths.get("vae_dir"):
        vae = AutoencoderKL.from_pretrained(paths["vae_dir"], torch_dtype=dtype)
    else:  # the original SDXL VAE is only stable in float32
        vae = AutoencoderKL.from_pretrained(base, subfolder="vae", variant="fp16", torch_dtype=torch.float32)
    scheduler = DDIMScheduler.from_pretrained(base, subfolder="scheduler", timestep_spacing="trailing")
    pipe = ExtendedStableDiffusionXLPipeline.from_pretrained(
        base, unet=unet, vae=vae, scheduler=scheduler, torch_dtype=dtype, variant="fp16", use_safetensors=True,
        add_watermarker=False)
    pipe.vae.enable_slicing()
    pipe.to(device)
    prompt_embeds, _, pooled, _ = pipe.encode_prompt("", device=device, do_classifier_free_guidance=False)
    pipe.text_encoder = pipe.text_encoder_2 = None  # only the empty prompt is ever used
    adapter = Path(paths["ip_adapter"])
    pipe.load_ip_adapter(str(adapter.parent), subfolder="", weight_name=adapter.name, image_encoder_folder=None)
    pipe.set_ip_adapter_scale(ip_adapter_scale)
    pipe.to(device, dtype=None)
    if pipe.unet.encoder_hid_proj is None:
        raise RuntimeError("The IP-Adapter was not loaded: embeddings would not affect the images")
    return pipe, (prompt_embeds, pooled)
