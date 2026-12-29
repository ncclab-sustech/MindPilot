"""Stages that build the simulation: image caches, encoders, synthetic EEG, ATM-S, pool features."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import common
from common import (
    CHANNELS, N_TEST, N_TRAIN, ImageSource, atms_path, backbone, basis_dir, build_encoder, eeg_features,
    encoder_path, load_atms, load_real_eeg, model_dir, predict_eeg, resize224, shared_dir, split_indices,
    synthetic_path, write_atomic, write_json)


# --------------------------------------------------------------------------- images

class _ImageDataset(Dataset):
    def __init__(self, source, names, preprocess):
        self.source, self.names, self.preprocess = source, names, preprocess

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        image = self.source.open(self.names[index])
        return self.preprocess(image), torch.from_numpy(resize224(image).copy())


def prepare_images(config, clip, workers=16):
    """Cache 224x224 pixels, CLIP image embeddings and CLIP text embeddings for all images."""
    out = shared_dir(config) / "images"
    source = ImageSource(config["paths"]["images"])
    if (len(source.train), len(source.test)) != (N_TRAIN, N_TEST):
        raise ValueError(f"Expected {N_TRAIN} + {N_TEST} images, found {len(source.train)} + {len(source.test)}")
    for split, names in (("test", source.test), ("train", source.train)):
        if (out / f"clip_{split}.npy").exists():
            continue
        pixels, embeds = [], []
        loader = DataLoader(_ImageDataset(source, names, clip.preprocess), batch_size=64, num_workers=workers)
        for tensors, small in loader:
            embeds.append(clip.images(tensors).cpu().numpy())
            pixels.append(small.numpy())
        concepts = sorted({name.split("/")[1] for name in names})
        texts = [f"This picture is {c.split('_', 1)[1]}" for c in concepts]
        text = np.concatenate([clip.texts(texts[i:i + 256]).cpu().numpy() for i in range(0, len(texts), 256)])
        write_atomic(out / f"pixels_{split}.npy", lambda tmp: np.save(tmp, np.concatenate(pixels)))
        write_atomic(out / f"text_{split}.npy", lambda tmp: np.save(tmp, text))
        write_json(out / f"names_{split}.json", names)
        write_atomic(out / f"clip_{split}.npy", lambda tmp: np.save(tmp, np.concatenate(embeds)))  # last: marks done


def load_images(config, what, split):
    return np.load(shared_dir(config) / "images" / f"{what}_{split}.npy", mmap_mode="r")


# --------------------------------------------------------------------------- encoders

def _batches(indices, batch_size, rng=None):
    order = rng.permutation(indices) if rng is not None else np.asarray(indices)
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def fit_linear_basis(config, dnn, device):
    """The part of a linear encoder that does not depend on the subject."""
    import linear_encoder

    folder, settings = basis_dir(config, dnn), config["linear_encoder"]
    if common.already_trained(folder / "basis.pt", settings):
        return
    indices = np.concatenate(split_indices(config, settings["max_images"]))  # all 16,540 images outside smoke tests
    weights = config["paths"]["torchvision_weights"][backbone(dnn)]
    network = linear_encoder.load_backbone(backbone(dnn), weights, device)
    write_json(folder / "basis.json", {"settings": settings, "images": len(indices)})
    share = linear_encoder.fit_basis(network, load_images(config, "pixels", "train"), indices, folder, settings, device)
    write_json(folder / "basis.json", {"settings": settings, "images": len(indices), "explained_variance": share})


def train_linear_encoder(config, subject, dnn, device):
    """Regression of the trial-averaged EEG on the components. Test images and test EEG are not used."""
    import linear_encoder

    path, settings = encoder_path(config, subject, dnn), config["linear_encoder"]
    if common.already_trained(path, settings):
        return
    basis = torch.load(basis_dir(config, dnn) / "basis.pt", map_location="cpu", weights_only=True)
    indices = basis["indices"].numpy()
    eeg = load_real_eeg(config, subject, "train")[indices].mean(1).reshape(len(indices), -1)
    regression = linear_encoder.fit_regression(basis, eeg)
    # Images outside a smoke-test subset keep zeros and are never used
    fitted = np.zeros((N_TRAIN, len(CHANNELS), 250), dtype=np.float32)
    fitted[indices] = (regression["intercept"] + linear_encoder.training_components(basis) @ regression["beta"]
                       ).reshape(-1, len(CHANNELS), 250).numpy()
    write_atomic(synthetic_path(config, subject, dnn, "train"), lambda tmp: np.save(tmp, fitted))
    encoder = common.linear_encoder(config, dnn, regression, device)
    test = predict_eeg(encoder, load_images(config, "pixels", "test"), device)
    write_atomic(synthetic_path(config, subject, dnn, "test"), lambda tmp: np.save(tmp, test))
    write_json(path.with_suffix(".json"), {"subject": subject, "dnn": dnn, "settings": settings,
                                           "accuracy": encoder_accuracy(config, subject, dnn)})
    write_atomic(path, lambda tmp: torch.save({**regression, "channels": CHANNELS}, tmp))


def train_encoder(config, subject, dnn, device):
    """Same recipe as encoding/synthesizing_eeg_data/end_to_end_encoding.py, on cached images.

    MSE, RAdam, epoch with the lowest validation loss. Test images and test EEG are not used.
    """
    path, settings = encoder_path(config, subject, dnn), config["encoder_training"]
    if common.already_trained(path, settings):
        return
    torch.manual_seed(config["seed"])
    rng = common.rng_for(config, subject)
    train, val = split_indices(config, settings["max_images"])
    images = load_images(config, "pixels", "train")
    if not settings["max_images"]:
        images = np.asarray(images)  # full training: keep the pixels in memory
    eeg = load_real_eeg(config, subject, "train").mean(1)
    eeg = torch.from_numpy(eeg.reshape(len(eeg), -1))

    network = build_encoder(dnn, config["paths"]["torchvision_weights"][dnn]).to(device)
    optimizer = torch.optim.RAdam(network.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def loss_of(batch):
        batch = np.sort(batch)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            prediction = network(common.normalize_images(images[batch], device))
            return F.mse_loss(prediction, eeg[batch].to(device))

    best = {"val_loss": float("inf")}
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        network.train()
        total = 0.0
        for batch in _batches(train, settings["batch_size"], rng):
            loss = loss_of(batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(batch)
        network.eval()
        with torch.no_grad():
            val_loss = sum(loss_of(b).item() * len(b) for b in _batches(val, 256)) / len(val)
        history.append({"epoch": epoch, "train_loss": total / len(train), "val_loss": val_loss})
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Encoder training diverged: {history[-1]}")
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "best_model": copy.deepcopy(network.state_dict())}
    best["best_model"] = {k: v.cpu() for k, v in best["best_model"].items()}
    best["channels"] = CHANNELS
    network.load_state_dict(best["best_model"])
    network.eval()
    # Images outside a smoke-test subset keep zeros and are never used
    used = {"train": np.sort(np.concatenate([train, val])), "test": np.arange(N_TEST)}
    for split, total in (("train", N_TRAIN), ("test", N_TEST)):
        synthetic = np.zeros((total, len(CHANNELS), 250), dtype=np.float32)
        synthetic[used[split]] = predict_eeg(network, load_images(config, "pixels", split)[used[split]], device)
        write_atomic(synthetic_path(config, subject, dnn, split), lambda tmp: np.save(tmp, synthetic))
    write_json(path.with_suffix(".json"), {
        "subject": subject, "dnn": dnn, "settings": settings, "best_epoch": best["epoch"], "val_loss": best["val_loss"],
        "history": history, "accuracy": encoder_accuracy(config, subject, dnn)})
    write_atomic(path, lambda tmp: torch.save(best, tmp))


def encoder_accuracy(config, subject, dnn):
    """Prediction accuracy on the 200 test images with the protocol of Table 1."""
    from metrics import CORRECTED_SLICE, aggregate_window, split_half_metrics

    real = np.asarray(load_real_eeg(config, subject, "test"))
    synthetic = np.load(synthetic_path(config, subject, dnn, "test"))
    result = split_half_metrics(real, synthetic)
    return {name: 100 * aggregate_window(result[name], CORRECTED_SLICE)
            for name in ("model_performance", "noise_ceiling_low")}


# --------------------------------------------------------------------------- ATM-S

def _atms_data(config, subject, source, split):
    """EEG trials and the image index of every trial. source: an encoder name or 'real'."""
    if source == "real":
        eeg = load_real_eeg(config, subject, split)
        if split == "test":
            return eeg.mean(1), np.arange(len(eeg))
        return eeg.reshape(-1, len(CHANNELS), 250), np.repeat(np.arange(len(eeg)), eeg.shape[1])
    eeg = np.load(synthetic_path(config, subject, source, split), mmap_mode="r")
    return eeg, np.arange(len(eeg))


def retrieval_accuracy(features, candidates):
    """200-way top-1 and top-5 accuracy; row i of both arrays belongs to image i."""
    ranks = np.array([common.target_rank(features[i], i, candidates)[0] for i in range(len(features))])
    return {"top1": float((ranks == 1).mean()), "top5": float((ranks <= 5).mean())}


def train_atms(config, subject, source, device):
    """ATM-S with the loss and optimizer of model/ATMS_retrieval.py.

    The epoch is chosen on the 1,000 validation images; test retrieval is only reported.
    """
    path, settings = atms_path(config, subject, source), config["atms_training"]
    if common.already_trained(path, settings):
        return
    torch.manual_seed(config["seed"])
    rng = common.rng_for(config, subject, 1)
    train_images, val_images = split_indices(config, settings["max_images"])
    eeg, image_of = _atms_data(config, subject, source, "train")
    eeg = np.asarray(eeg)
    train = np.flatnonzero(np.isin(image_of, train_images))
    val = np.flatnonzero(np.isin(image_of, val_images))
    val = val[np.unique(image_of[val], return_index=True)[1]]  # one trial per validation image
    image_embeds = F.normalize(torch.from_numpy(np.array(load_images(config, "clip", "train"))), dim=-1)
    text_embeds = F.normalize(torch.from_numpy(np.array(load_images(config, "text", "train"))), dim=-1)

    network = common.new_atms().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=settings["lr"])

    def loss_of(batch):
        ids = torch.full((len(batch),), subject, dtype=torch.long, device=device)
        features = network(torch.from_numpy(eeg[batch]).to(device), ids).float()
        index = image_of[batch]
        image_loss = network.loss_func(features, image_embeds[index].to(device), network.logit_scale)
        text_loss = network.loss_func(features, text_embeds[index // common.PER_CONCEPT].to(device),
                                      network.logit_scale)
        return (1 - settings["text_weight"]) * image_loss + settings["text_weight"] * text_loss

    best = {"val_loss": float("inf")}
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        network.train()
        losses = []
        for batch in _batches(train, settings["batch_size"], rng):
            if len(batch) < settings["batch_size"]:
                continue
            loss = loss_of(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        network.eval()
        with torch.no_grad():
            val_loss = loss_of(val).item()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss})
        if not np.isfinite(val_loss):
            raise RuntimeError(f"ATM-S training diverged: {history[-1]}")
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch,
                    "eeg_model_state_dict": copy.deepcopy(network.state_dict())}
    best["eeg_model_state_dict"] = {k: v.cpu() for k, v in best["eeg_model_state_dict"].items()}
    best["channels"] = CHANNELS
    network.load_state_dict(best["eeg_model_state_dict"])
    network.eval()
    test_eeg, _ = _atms_data(config, subject, source, "test")
    test = retrieval_accuracy(eeg_features(network, test_eeg, subject, device), load_images(config, "clip", "test"))
    write_json(path.with_suffix(".json"), {
        "subject": subject, "source": source, "settings": settings, "best_epoch": best["epoch"],
        "val_loss": best["val_loss"], "history": history, "test_200way": test})
    write_atomic(path, lambda tmp: torch.save(best, tmp))


# --------------------------------------------------------------------------- pool features

def pool_path(config, subject):
    return model_dir(config) / "pool" / f"sub-{subject:02d}.npz"


def cache_pool(config, subject, device):
    """EEG features of the 200 test images: both simulated brains, and the real recordings."""
    path = pool_path(config, subject)
    if path.exists():
        return
    arrays = {}
    for role, dnn in config["encoders"].items():
        synthetic = np.load(synthetic_path(config, subject, dnn, "test"))
        arrays[role] = eeg_features(load_atms(config, subject, dnn, device), synthetic, subject, device)
    if "real" in atms_sources(config):
        real = load_real_eeg(config, subject, "test").mean(1)
        arrays["real"] = eeg_features(load_atms(config, subject, "real", device), real, subject, device)
    write_atomic(path, lambda tmp: _save_npz(tmp, arrays))


def _save_npz(tmp, arrays):
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)


def atms_sources(config):
    """ATM-S models: one per simulated brain, plus one on real EEG (its targets, and a reference)."""
    return [*config["encoders"].values(), "real"]
