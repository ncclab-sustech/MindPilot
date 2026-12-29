"""
Table A.4: DDPO with the learning rate of benchmark_config_total.json (ddpo) and of the public DDPO code (ddpo_lr3e-4).

Targets, seeds, encoders and score are those of run_search.py. The smaller budgets are the first part of the 200-image run.
"untrained" is the score of the generator before any update.

Usage: python experiments/table_a4/run_ddpo.py
"""

from itertools import count

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

from common import BUDGETS, CONFIG, N_FINAL, SUBJECT, load_target, pack, parse_args, run_all, run_seed, write_result

import benchmark_framework_total as benchmark
from benchmark_offline_generation import pipe as base_pipe, vlmodel
from model.ddpo_sampling import pipeline_with_logprob

TOP = max(BUDGETS)


class PipelineOnGPU(StableDiffusionXLPipeline):
    """The wrapper moves the pipeline to the CPU and back for every batch to save memory. Not needed here, and slow."""

    def to(self, *args, **kwargs):
        return self


vlmodel.cpu()  # DDPO does not use CLIP
pipe = PipelineOnGPU(**base_pipe.components)  # same SDXL-Lightning weights, no IP-Adapter
base = benchmark.BaseMethod(CONFIG["methods"]["ddpo"])
ddpo = benchmark.DDPOWrapper(CONFIG["methods"]["ddpo"], shared_models={
    "sdxl_pipe": pipe,
    "eeg_model": base._load_eeg_model(base.config["eeg_model_path"]),
    "encoding_model": base._load_encoding_model(base.config["encoding_model_path"]),
})
LEARNING_RATES = {"ddpo": ddpo.learning_rate, "ddpo_lr3e-4": 3e-4}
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
    scores = [score_one(eeg, target_feature, SUBJECT) for eeg in ddpo._generate_eeg_from_images(images)]
    pipe.unet.train(training)
    return images, scores


def run_one(name, target, seed):
    target_feature = load_target(target)
    s = run_seed(seed, target)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed(s)
    ddpo.learning_rate = LEARNING_RATES[name]
    batches = count()
    ddpo.next_seed = lambda: 9_000_000_000 + s * 10_000 + next(batches)

    images, scores = new_images(target_feature, s, 0)
    untrained = pack(args, target, seed, "untrained", TOP, images, scores, evaluated=0)
    write_result(args, target, seed, "untrained", {budget: untrained for budget in BUDGETS})

    train_scores, out = [], {}

    def logged_score(*a, **k):
        train_scores.append(score_one(*a, **k))
        return train_scores[-1]

    def after_update(n_images):
        for budget in BUDGETS[:-1]:
            if n_images == budget // ddpo.batch_size * ddpo.batch_size:
                out[budget] = pack(args, target, seed, name, budget, *new_images(target_feature, s, budget), evaluated=n_images)

    ddpo._compute_eeg_similarity_reward, ddpo.after_update = logged_score, after_update
    result = ddpo.optimize(target_feature, target, TOP)
    ddpo._compute_eeg_similarity_reward, ddpo.after_update = score_one, None

    n = len(train_scores) - N_FINAL
    out[TOP] = pack(args, target, seed, name, TOP, result["images"], result["rewards"], evaluated=n)
    write_result(args, target, seed, name, out, train_scores=[float(v) for v in train_scores[:n]])


args = parse_args(["ddpo", "ddpo_lr3e-4"])
run_all(args, run_one)
