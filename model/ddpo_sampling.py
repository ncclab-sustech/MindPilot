"""
SDXL sampling that also returns the log-probability of every denoising step, as DDPO, DPOK and D3PO need.

The public DDPO and D3PO repositories only provide this for Stable Diffusion 1.x. The step below follows
their formula: a DDIM step with noise, whose Gaussian log-density is averaged over the latent dimensions.
"""

import math

import torch

_prompt_cache = {}


def ddim_step_with_logprob(scheduler, noise_pred, timestep, sample, eta=1.0, generator=None, prev_sample=None):
    """
    One DDIM step.

    Args:
        prev_sample: the stored next latents when an old trajectory is scored again, None to draw new ones

    Returns:
        prev_sample, log_prob of shape (batch,)
    """
    if eta <= 0:
        raise ValueError("DDPO needs eta > 0: without noise the log-probability divides by zero and there is no policy gradient.")

    t = int(timestep)
    t_prev = t - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    alpha = scheduler.alphas_cumprod[t].item()
    alpha_prev = (scheduler.alphas_cumprod[t_prev] if t_prev >= 0 else scheduler.final_alpha_cumprod).item()

    x, eps = sample.float(), noise_pred.float()
    x0 = (x - math.sqrt(1 - alpha) * eps) / math.sqrt(alpha)
    std = eta * math.sqrt((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev))
    mean = math.sqrt(alpha_prev) * x0 + math.sqrt(1 - alpha_prev - std ** 2) * eps

    if prev_sample is None:
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        # Round to the latent dtype before scoring, so that sampling and training score the same point
        prev_sample = (mean + std * noise).to(sample.dtype)

    log_prob = -((prev_sample.detach().float() - mean) ** 2) / (2 * std ** 2) - math.log(std) - 0.5 * math.log(2 * math.pi)
    return prev_sample, log_prob.mean(dim=tuple(range(1, log_prob.ndim)))


def _encode_prompt(pipe, prompt, device):
    if prompt not in _prompt_cache:
        with torch.no_grad():
            embeds, _, pooled, _ = pipe.encode_prompt(
                prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=False)
        _prompt_cache[prompt] = (embeds, pooled)
    return tuple(e.to(device) for e in _prompt_cache[prompt])


def pipeline_with_logprob(pipe, prompt, latents=None, num_inference_steps=8, eta=1.0, output_type="pt", generator=None,
                          given_trajectory=None, step_callback=None, max_steps=None, with_grad=True, images_per_noise=1):
    """
    Sample images without classifier-free guidance, or score a stored trajectory again with gradients.

    Args:
        prompt: list of prompts, one image each
        given_trajectory: (batch, steps, C, H, W) stored next latents. If set, gradients are enabled and no image is decoded
        step_callback: called as step_callback(step_index, log_prob, noise_pred) after every step
        with_grad: False to score a stored trajectory without gradients
        images_per_noise: 2 starts every two consecutive images from the same noise, as D3PO does
        max_steps: stop after this many steps (training uses only the first ones)

    Returns:
        images in [0, 1] (or latents, or None when scoring), list of latents, list of log-probabilities
    """
    unet = pipe.unet
    device = unet.device
    n = len(prompt)
    size = unet.config.sample_size
    pixels = size * pipe.vae_scale_factor

    embeds, pooled = zip(*[_encode_prompt(pipe, p, device) for p in prompt])
    embeds, pooled = torch.cat(embeds), torch.cat(pooled)
    time_ids = torch.tensor([[pixels, pixels, 0, 0, pixels, pixels]], device=device, dtype=embeds.dtype).repeat(n, 1)
    condition = {"text_embeds": pooled, "time_ids": time_ids}

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    if latents is None:
        latents = torch.randn((n // images_per_noise, unet.config.in_channels, size, size), generator=generator, device=device, dtype=torch.float32)
        latents = latents.repeat_interleave(images_per_noise, dim=0)
        latents = latents.to(embeds.dtype) * pipe.scheduler.init_noise_sigma

    scoring = given_trajectory is not None
    if scoring:
        unet.enable_gradient_checkpointing()

    all_latents, log_probs = [latents], []
    with torch.set_grad_enabled(scoring and with_grad):
        for i, t in enumerate(pipe.scheduler.timesteps[:max_steps]):
            noise_pred = unet(latents, t, encoder_hidden_states=embeds, added_cond_kwargs=condition, return_dict=False)[0]
            latents, log_prob = ddim_step_with_logprob(
                pipe.scheduler, noise_pred, t, latents, eta, generator, given_trajectory[:, i] if scoring else None)
            if step_callback is not None:
                step_callback(i, log_prob, noise_pred)
            all_latents.append(latents)
            log_probs.append(log_prob)

    if scoring:
        return None, all_latents, log_probs
    if output_type == "latent":
        return latents, all_latents, log_probs

    with torch.no_grad():
        images = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
    return (images / 2 + 0.5).clamp(0, 1), all_latents, log_probs
