"""
Table A.4: DDPO, DPOK and D3PO, each with the learning rate of benchmark_config_total.json (3e-5, as in the public D3PO code)
and of the public DDPO code (..._lr3e-4). The three methods differ only in the loss, and D3PO draws each pair of images from the same noise.

Targets, seeds, encoders and score are those of run_search.py. The smaller budgets are the first part of the 200-image run.
"untrained" is the score of the generator before any update.

Usage: python experiments/table_a4/run_ddpo.py
The linear encoder keeps 7 GB on the GPU. Set MINDPILOT_ENCODER_DEVICE=cpu if the card is too small; the rest needs about 8 GB.
"""

import os
from itertools import count

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

from common import BUDGETS, CONFIG, N_FINAL, SUBJECT, load_target, pack, parse_args, result_file, run_all, run_seed, write_result

import benchmark_framework_total as benchmark
from model.ddpo_sampling import _encode_prompt as encode_prompt, pipeline_with_logprob

TOP = max(BUDGETS)


class PipelineOnGPU(StableDiffusionXLPipeline):
    """The wrapper moves the pipeline to the CPU and back for every batch to save memory. Not needed here, and slow."""

    def to(self, *args, **kwargs):
        return self


# SDXL-Lightning without IP-Adapter. The prompt is always empty: its embedding is computed once, and the text encoders leave the GPU
pipe = PipelineOnGPU(**benchmark.DDPOWrapper._create_independent_pipeline(None, "cpu").components)
pipe.text_encoder.cuda()
pipe.text_encoder_2.cuda()
encode_prompt(pipe, "", "cuda")
pipe.text_encoder.cpu()
pipe.text_encoder_2.cpu()
torch.cuda.empty_cache()
pipe.unet.cuda()
pipe.vae.cuda()
base = benchmark.BaseMethod(CONFIG["methods"]["ddpo"])
encoder = benchmark.BaseMethod(CONFIG["methods"]["ddpo"], device=os.environ.get("MINDPILOT_ENCODER_DEVICE", "cuda"))
encoder.encoding_model = encoder._load_encoding_model(encoder.config["encoding_model_path"])
shared_models = {
    "sdxl_pipe": pipe,
    "eeg_model": base._load_eeg_model(base.config["eeg_model_path"]),
    "encoding_model": encoder.encoding_model,
}
WRAPPERS = {"ddpo": benchmark.DDPOWrapper, "dpok": benchmark.DPOKWrapper, "d3po": benchmark.D3POWrapper}
METHODS = {}  # name: (optimizer, learning rate)
for key, wrapper in WRAPPERS.items():
    optimizer = wrapper(CONFIG["methods"][key], shared_models=shared_models)
    optimizer._generate_eeg_from_images = encoder._generate_eeg_from_images
    METHODS[key], METHODS[key + "_lr3e-4"] = (optimizer, optimizer.learning_rate), (optimizer, 3e-4)
ddpo = METHODS["ddpo"][0]
score_one = ddpo._compute_eeg_similarity_reward
torch.cuda.empty_cache()


def new_images(target_feature, s, budget):
    """5 images of the current generator and their scores. Uses its own noise, so training is not affected."""
    training = pipe.unet.training
    pipe.unet.eval()
    images = []
    for k in range(N_FINAL):
        generator = torch.Generator("cuda").manual_seed(9_500_000_000 + s * 10_000 + budget * 10 + k)
        with torch.no_grad():
            image = pipeline_with_logprob(
                pipe, prompt=[""], num_inference_steps=ddpo.num_inference_steps, eta=ddpo.eta, generator=generator)[0][0]
        images.append(Image.fromarray((image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)))
    scores = [score_one(eeg, target_feature, SUBJECT) for eeg in encoder._generate_eeg_from_images(images)]
    pipe.unet.train(training)
    return images, scores


def run_one(name, target, seed):
    target_feature = load_target(target)
    s = run_seed(seed, target)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed(s)
    method, method.learning_rate = METHODS[name]
    batches = count()
    method.next_seed = lambda: 9_000_000_000 + s * 10_000 + next(batches)

    if not os.path.exists(result_file(args, target, seed, "untrained")):
        images, scores = new_images(target_feature, s, 0)
        untrained = pack(args, target, seed, "untrained", TOP, images, scores, evaluated=0)
        write_result(args, target, seed, "untrained", {budget: untrained for budget in BUDGETS})

    train_scores, out = [], {}

    def logged_score(*a, **k):
        train_scores.append(score_one(*a, **k))
        return train_scores[-1]

    def after_update(n_images):
        for budget in BUDGETS[:-1]:
            if n_images == budget // method.batch_size * method.batch_size:
                out[budget] = pack(args, target, seed, name, budget, *new_images(target_feature, s, budget), evaluated=n_images)

    method._compute_eeg_similarity_reward, method.after_update = logged_score, after_update
    result = method.optimize(target_feature, target, TOP)
    method._compute_eeg_similarity_reward, method.after_update = score_one, None

    n = len(train_scores) - N_FINAL
    out[TOP] = pack(args, target, seed, name, TOP, result["images"], result["rewards"], evaluated=n)
    write_result(args, target, seed, name, out, train_scores=[float(v) for v in train_scores[:n]])


args = parse_args(list(METHODS))
run_all(args, run_one)
