"""
Table A.4: pool selection, MindPilot (offline and closed-loop), BO and CMA-ES.

'algorithm2' is MindPilot (Closed-loop): Algorithm 2 with the score table of Eqs. (1)-(3). The other optimizers run
as in benchmark_framework_total.py; 'closed' is its older closed loop, which has no score table. Every method is then
scored in the same way: the mean EEG similarity of 5 new images, generated from the embedding the method ends with.

Usage: python experiments/table_a4/run_search.py
"""

import random

import numpy as np
import torch

from common import BUDGETS, CONFIG, N_FINAL, SUBJECT, load_target, open_image, pack, parse_args, run_all, run_seed, write_result

import benchmark_framework_total as benchmark
import model.pseudo_target_model as pseudo_target_model
from benchmark_offline_generation import preprocess_train, vlmodel
from pool_retrieval import sample_parent_neighbors
from value_table import ValueTable

TOP = max(BUDGETS)
N_INIT, N_PARENTS, SEGMENT = 10, 4, 512  # Algorithm 2: photos of the first round, parents per round, crossover length


class KeptGP(pseudo_target_model.PseudoTargetModel):
    """The closed-loop wrapper drops its GP when it returns. Keep it: the final images are generated with it."""
    last = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        KeptGP.last = self


pseudo_target_model.PseudoTargetModel = KeptGP


class Recorder:
    """Log the embeddings and scores of a wrapper in order, without changing what it does."""

    def __init__(self, method):
        self.method, self.embeddings, self.scores = method, [], []
        score = method._compute_eeg_similarity_reward

        def logged_score(*args, **kwargs):
            self.scores.append(score(*args, **kwargs))
            return self.scores[-1]
        method._compute_eeg_similarity_reward = logged_score

        if hasattr(method, "_clip_embedding_to_image"):
            draw = method._clip_embedding_to_image

            def logged_draw(embedding):
                self.embeddings.append(np.asarray(embedding, dtype=np.float32))
                return draw(embedding)
            method._clip_embedding_to_image = logged_draw

    def stop(self):
        for name in ("_compute_eeg_similarity_reward", "_clip_embedding_to_image"):
            self.method.__dict__.pop(name, None)


def embed(images):
    with torch.no_grad():
        return vlmodel.encode_image(torch.stack([preprocess_train(image) for image in images]).cuda()).float()


pool_images = [open_image(i) for i in range(200)]
torch.manual_seed(0)  # preprocess_train crops at random, so without a seed the embeddings differ from run to run
pool = torch.cat([embed(pool_images[i:i + 20]) for i in range(0, 200, 20)])
embedding_norm = pool.norm(dim=1).mean().item()
vlmodel.transformer = vlmodel.token_embedding = None  # the text half of CLIP is not used

shared = {"vlmodel": vlmodel, "preprocess_train": preprocess_train}
base = benchmark.BaseMethod(CONFIG["methods"]["pseudo_model"])
shared["eeg_model"] = base._load_eeg_model(base.config["eeg_model_path"])
shared["encoding_model"] = base._load_encoding_model(base.config["encoding_model_path"])
offline = benchmark.PseudoModelWrapper(CONFIG["methods"]["pseudo_model"], shared_models=shared)
closed = benchmark.HeuristicClosedLoopWrapper(CONFIG["methods"]["heuristic_closedloop"], shared_models=shared)
bo = benchmark.BayesianOptimizationWrapper(CONFIG["methods"]["bayesian_opt"], shared_models=shared)
cma_es = benchmark.CMAESWrapper(CONFIG["methods"]["cma_es"], shared_models=shared)
for method in (offline, closed):  # drop their second copies of the same models
    method.eeg_model, method.encoding_model = shared["eeg_model"], shared["encoding_model"]
for method in (bo, cma_es):
    method.embedding_norm = embedding_norm
torch.cuda.empty_cache()
print(f"Mean length of the CLIP image embeddings: {embedding_norm:.4f}", flush=True)


def score(images, target_feature):
    return [base_score(eeg, target_feature, SUBJECT) for eeg in cma_es._generate_eeg_from_images(images)]


base_score = cma_es._compute_eeg_similarity_reward


def final_noise(s, budget):
    """Noise of the final images. Never the seed of the global stream, which draws the denoising noise."""
    return torch.Generator(device="cuda").manual_seed(7_000_000 + s * 10 + BUDGETS.index(budget))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed(s)


def run_pool_selection(target, target_feature, s, save):
    """Best photo of the images MindPilot (Offline) would see, then 5 images from its embedding. No surrogate."""
    others = [i for i in range(200) if i != target]
    pool_scores = score([pool_images[i] for i in others], target_feature)
    for budget in BUDGETS:
        np.random.seed(s)
        pick = np.random.choice(len(others), size=min(budget, len(others)), replace=False)
        best = others[pick[int(np.argmax([pool_scores[i] for i in pick]))]]
        cma_es.torch_generator = final_noise(s, budget)
        torch.manual_seed(s + budget)
        cma_es.embedding_norm = 1.0  # a photo's embedding already has its own length
        images = [cma_es._clip_embedding_to_image(pool[best].cpu().numpy()) for _ in range(N_FINAL)]
        cma_es.embedding_norm = embedding_norm
        save(budget, images, score(images, target_feature), len(pick))


def run_mindpilot(method, target, target_feature, s, save):
    results = {}
    for budget in BUDGETS:
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s + budget)
        method.generator.generator = final_noise(s, budget)
        if method is closed and budget == 10 and 5 in results:
            save(10, *results[5])  # 10 samples allow only the first round, as 5 do
            continue
        recorder = Recorder(method)
        result = method.optimize(target_feature, target, budget)
        recorder.stop()
        if method is offline:
            results[budget] = (result["images"], result["rewards"], len(recorder.scores) - N_FINAL)
        else:
            # The wrapper reports the 5 best images of its last round. Generate 5 new ones instead, from the best embedding
            gp = KeptGP.last
            embeddings, costs = gp.get_model_data()
            method.generator.pseudo_target_model = gp
            method.generator.generator = final_noise(s, budget)
            images = []
            with torch.no_grad():
                for _ in range(N_FINAL):
                    start = embeddings[int(torch.argmin(costs))].unsqueeze(0).clone()
                    images += method.generator.generate(None, None, None, start_embedding=start)
            results[budget] = (images, score(images, target_feature), len(recorder.scores))
        save(budget, *results[budget])
        method.reset()


def run_algorithm2(target, target_feature, s, save):
    """Algorithm 2: every round shows 2 children of the parents and 4 photos close to the parents.

    One run at the largest budget; the smaller budgets are its first rounds. The generator and its GP guidance are the
    same as in 'offline' and 'closed'. The GP is refitted to all images shown so far before every round.
    """
    generator = closed.generator
    others = [i for i in range(200) if i != target]
    np.random.seed(s)
    first = [int(i) for i in np.random.choice(len(others), size=N_INIT, replace=False)]  # also the first of 'offline'
    torch.manual_seed(s)
    loop_noise = torch.Generator(device="cuda").manual_seed(6_000_000 + s)

    # An image is known by its row in embeds and in the table: the photos first, then the generated images
    embeds, table = pool[others].clone(), ValueTable(pool[others], standardize=False)  # as in the reported runs
    rewards, used = {}, set()  # rewards: in the order in which the images were shown

    def show(indices, images):
        rewards.update(zip(indices, score(images, target_feature), strict=True))

    def show_photos(indices):
        used.update(indices)
        show(indices, [pool_images[others[i]] for i in indices])

    def update_table(indices):
        table.update(indices, [rewards[i] for i in indices])

    def generate(starts, noise):
        gp = KeptGP(dimension=embeds.shape[1], noise_level=1e-4).cuda()
        costs = -generator.reward_scaling_factor * torch.tensor(list(rewards.values()), device="cuda")
        gp.add_model_data(embeds[list(rewards)], costs)
        generator.pseudo_target_model, generator.generator = gp, noise
        with torch.no_grad():
            return [image for start in starts for image in generator.generate(
                None, None, None, start_embedding=start[None].clone())]

    def run_round():
        nonlocal embeds
        parents = table.sample(N_PARENTS, candidates=list(rewards))
        a, b = np.random.choice(parents, size=2, replace=False)
        start = np.random.randint(embeds.shape[1] - SEGMENT + 1)
        segment = slice(start, start + SEGMENT)
        starts = embeds[[a, b]]
        starts[0, segment], starts[1, segment] = embeds[b, segment], embeds[a, segment]
        images = generate(starts, loop_noise)
        photos = [int(i) for i in sample_parent_neighbors(embeds[parents], embeds[:len(others)], range(len(others)), used)]
        child_embeds = embed(images)
        children = table.extend(child_embeds)
        embeds = torch.cat([embeds, child_embeds])
        show(children, images)
        show_photos(photos)
        update_table([*children, *photos, *parents])  # the parents' responses are known, they cost no budget

    for budget in BUDGETS:
        if len(rewards) < N_INIT:
            show_photos(first[len(rewards):budget])
            if len(rewards) == N_INIT:
                update_table(first)
        while N_INIT <= len(rewards) <= budget - 2 - N_PARENTS:
            run_round()
        with torch.random.fork_rng(devices=[0]):  # the final images must not change the rounds that follow
            best = embeds[max(rewards, key=rewards.get)]
            images = generate([best] * N_FINAL, final_noise(s, budget))
            save(budget, images, score(images, target_feature), len(rewards))
    closed.reset()


def run_optimizer(method, target, target_feature, s, save):
    """BO or CMA-ES at the largest budget. The smaller budgets are the first part of the same run."""
    method.rng = np.random.RandomState(s)
    method.torch_generator = torch.Generator(device="cuda").manual_seed(8_000_000 + s)
    if method is cma_es:
        np.random.seed(s + 1)  # the wrapper takes the seed of the cma package from the global state
    recorder = Recorder(method)
    result = method.optimize(target_feature, target, TOP)
    recorder.stop()
    n = len(recorder.scores) - N_FINAL
    save(TOP, result["images"], result["rewards"], n)
    for budget in BUDGETS[:-1]:
        best = recorder.embeddings[int(np.argmax(recorder.scores[:budget]))]
        method.torch_generator = final_noise(s, budget)
        images = [method._clip_embedding_to_image(best) for _ in range(N_FINAL)]
        save(budget, images, score(images, target_feature), min(budget, n))


def run_one(name, target, seed):
    target_feature = load_target(target)
    s = run_seed(seed, target)
    seed_all(s)
    out = {}

    def save(budget, images, scores, evaluated):
        out[budget] = pack(args, target, seed, name, budget, images, scores, evaluated=evaluated)

    if name == "pool_selection":
        run_pool_selection(target, target_feature, s, save)
    elif name == "algorithm2":
        run_algorithm2(target, target_feature, s, save)
    elif name in ("offline", "closed"):
        run_mindpilot({"offline": offline, "closed": closed}[name], target, target_feature, s, save)
    else:
        run_optimizer({"bo": bo, "cma": cma_es}[name], target, target_feature, s, save)
    write_result(args, target, seed, name, out)


args = parse_args(["pool_selection", "offline", "algorithm2", "closed", "bo", "cma"])
run_all(args, run_one)
