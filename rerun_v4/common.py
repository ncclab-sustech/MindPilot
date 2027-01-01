"""Shared pieces of the v4 simulation rerun: config, data, EEG models and scores."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for folder in ("model", "encoding/synthesizing_eeg_data", "encoding/table1_reproduction"):
    sys.path.insert(0, str(ROOT / folder))
sys.path.append(str(ROOT / "experiments"))  # value_table.py; last, because other modules there share names with model/

from encoding_config import BRAIN_REGIONS, align_eeg_times_to_tensor, load_npy_dict  # noqa: E402

CHANNELS = BRAIN_REGIONS["occipital_parietal"]  # O1 first, the order of every model in this rerun
N_TRAIN, N_TEST, N_CONCEPTS, PER_CONCEPT = 16540, 200, 1654, 10
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- config

def _merge(base, update):
    merged = dict(base)
    for key, value in update.items():
        merged[key] = _merge(merged[key], value) if isinstance(value, dict) and isinstance(
            merged.get(key), dict) else value
    return merged


def load_config(mode, config_path=None, paths_path=None):
    """Science settings of one mode plus the local paths. Every mode has its own output folder."""
    here = Path(__file__).resolve().parent
    config = json.loads(Path(config_path or here / "config.json").read_text())
    config = _merge({k: v for k, v in config.items() if k != "modes"}, config["modes"][mode])
    paths_path = Path(paths_path or os.environ.get("MINDPILOT_RERUN_PATHS", here / "paths.json"))
    if not paths_path.exists():
        raise FileNotFoundError(f"{paths_path} is missing: copy paths.example.json and fill it in")
    config["mode"] = mode
    config["paths"] = json.loads(paths_path.read_text())
    return config


def shared_dir(config):
    """Image and EEG caches: the same for every mode."""
    return Path(config["paths"]["output_dir"]) / "shared"


def model_dir(config):
    """Trained models. Pilot and main share them; smoke models are barely trained, so they stay apart."""
    return Path(config["paths"]["output_dir"]) / ("models_smoke" if config["mode"] == "smoke" else "models")


def run_dir(config):
    return Path(config["paths"]["output_dir"]) / config["mode"]


def fingerprint(config, condition):
    """Hash of everything that changes a closed-loop result, to refuse mixing old and new runs."""
    keys = ["seed", "encoders", "encoder_training", "atms_training", "loop", "gp", "generator"]
    if any(is_linear(dnn) for dnn in config["encoders"].values()):
        keys.append("linear_encoder")
    payload = json.dumps([{k: config[k] for k in keys}, config["conditions"][condition]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def already_trained(path, settings):
    """True if the model exists; refuses a model that was trained with other settings."""
    if not path.exists():
        return False
    if json.loads(path.with_suffix(".json").read_text())["settings"] != settings:
        raise RuntimeError(f"{path} was trained with other settings. Use a new output_dir, or remove it.")
    return True


def write_atomic(path, save):
    """Call save(tmp_path), then rename, so that an interrupted job never leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    try:
        save(str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    write_atomic(path, lambda tmp: Path(tmp).write_text(json.dumps(value, indent=1)))


def rng_for(config, *key):
    return np.random.default_rng([config["seed"], *key])


# --------------------------------------------------------------------------- images

class ImageSource:
    """THINGS-EEG2 images from images_set.zip (one large file, fast on network disks) or a folder."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = None
        if self.path.suffix == ".zip":
            with zipfile.ZipFile(self.path) as archive:
                names = archive.namelist()
        else:
            names = [str(p.relative_to(self.path)) for split in ("training_images", "test_images")
                     for p in (self.path / split).glob("*/*.jpg")]
        self.train = sorted(n for n in names if n.startswith("training_images/") and n.endswith(".jpg"))
        self.test = sorted(n for n in names if n.startswith("test_images/") and n.endswith(".jpg"))

    def open(self, name):
        if self.path.suffix != ".zip":
            return Image.open(self.path / name).convert("RGB")
        if self.zip is None:  # opened lazily: every DataLoader worker needs its own handle
            self.zip = zipfile.ZipFile(self.path)
        with self.zip.open(name) as handle:
            return Image.open(handle).convert("RGB")


def resize224(image):
    """uint8 224x224x3. With normalize_images this equals the Resize/ToTensor/Normalize of the paper."""
    return np.asarray(image.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


def normalize_images(batch, device):
    batch = torch.as_tensor(np.asarray(batch)).to(device).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (batch - mean) / std


def validation_mask(config):
    """100 validation concepts (1,000 images): the split of end_to_end_encoding.py."""
    from sklearn.utils import resample

    np.random.seed(config["seed"])
    concepts = np.sort(resample(np.arange(N_CONCEPTS), replace=False, n_samples=100))
    return np.isin(np.arange(N_TRAIN) // PER_CONCEPT, concepts)


def split_indices(config, max_images=None):
    """Training and validation image indices. max_images (smoke test only) takes a small subset."""
    mask = validation_mask(config)
    train, val = np.flatnonzero(~mask), np.flatnonzero(mask)
    if max_images:
        train, val = train[:max_images], val[:max(max_images // 8, 64)]
    return train, val


# --------------------------------------------------------------------------- EEG

def load_real_eeg(config, subject, split):
    """(images, repetitions, 17, 250) float32 in CHANNELS order. The 17 channels are cached."""
    cache = shared_dir(config) / "eeg" / f"sub-{subject:02d}_{split}.npy"
    if not cache.exists():
        name = {"train": "preprocessed_eeg_training.npy", "test": "preprocessed_eeg_test.npy"}[split]
        data = load_npy_dict(os.path.join(config["paths"]["eeg_dir"], f"sub-{subject:02d}", name))
        eeg, names = data["preprocessed_eeg_data"], list(data["ch_names"])
        expected = {"train": (N_TRAIN, 4), "test": (N_TEST, 80)}[split]
        if eeg.shape[:2] != expected or eeg.shape[3] != 250:
            raise ValueError(f"Unexpected {split} EEG shape {eeg.shape}")
        align_eeg_times_to_tensor(data["times"], eeg.shape[3])  # raises unless the axis is 0-996 ms
        # contiguous: np.save writes any other layout in 4 KB pieces, which takes half an hour on a network disk
        eeg = np.ascontiguousarray(eeg[:, :, [names.index(c) for c in CHANNELS]], dtype=np.float32)
        write_atomic(cache, lambda tmp: np.save(tmp, eeg))
    return np.load(cache, mmap_mode="r")


# --------------------------------------------------------------------------- models

def build_encoder(dnn, weights=None):
    """End-to-end image-to-EEG encoder: backbone with a 17 x 250 regression layer."""
    network = {"alexnet": torchvision.models.alexnet, "resnet50": torchvision.models.resnet50}[dnn](weights=None)
    if weights:
        network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    outputs = len(CHANNELS) * 250
    if dnn == "alexnet":
        network.classifier[6] = torch.nn.Linear(4096, outputs)
    else:
        network.fc = torch.nn.Linear(2048, outputs)
    return network


def is_linear(dnn):
    """'alexnet_linear' is the encoder of Table 1; 'alexnet' is the network trained end to end."""
    return dnn.endswith("_linear")


def backbone(dnn):
    return dnn.removesuffix("_linear")


def basis_dir(config, dnn):
    """Kernel PCA of a linear encoder: shared by all subjects."""
    return model_dir(config) / "linear" / backbone(dnn)


def encoder_path(config, subject, dnn):
    return model_dir(config) / "encoder" / f"sub-{subject:02d}_{dnn}.pt"


def synthetic_path(config, subject, dnn, split):
    return model_dir(config) / "synthetic_eeg" / f"sub-{subject:02d}_{dnn}_{split}.npy"


def atms_path(config, subject, source):
    return model_dir(config) / "atms" / f"sub-{subject:02d}_{source}.pt"


def linear_encoder(config, dnn, regression, device):
    from linear_encoder import LinearEncoder, load_backbone

    network = load_backbone(backbone(dnn), config["paths"]["torchvision_weights"][backbone(dnn)], device)
    return LinearEncoder(network, basis_dir(config, dnn), regression, device)


def load_encoder(config, subject, dnn, device):
    state = torch.load(encoder_path(config, subject, dnn), map_location="cpu", weights_only=True)
    if state["channels"] != CHANNELS:
        raise ValueError("Encoder was trained with another channel order")
    if is_linear(dnn):
        return linear_encoder(config, dnn, state, device)
    network = build_encoder(dnn)
    network.load_state_dict(state["best_model"])
    return network.to(device).eval()


def new_atms():
    from ATMS_retrieval import ATMS

    return ATMS()


def load_atms(config, subject, source, device):
    state = torch.load(atms_path(config, subject, source), map_location="cpu", weights_only=True)
    if state["channels"] != CHANNELS:
        raise ValueError("ATM was trained with another channel order")
    network = new_atms()
    network.load_state_dict(state["eeg_model_state_dict"])
    return network.to(device).eval()


@torch.no_grad()
def predict_eeg(encoder, images, device, batch_size=256):
    """images: uint8 (n, 224, 224, 3). Returns (n, 17, 250)."""
    parts = [encoder(normalize_images(images[i:i + batch_size], device)).float().cpu()
             for i in range(0, len(images), batch_size)]
    return torch.cat(parts).reshape(-1, len(CHANNELS), 250).numpy()


@torch.no_grad()
def eeg_features(atms, eeg, subject, device, batch_size=512):
    """ATM (ShallowNet version) embeddings (n, 1024), aligned with CLIP ViT-H-14 image embeddings."""
    parts = []
    for i in range(0, len(eeg), batch_size):
        batch = torch.as_tensor(np.array(eeg[i:i + batch_size], dtype=np.float32)).to(device)
        ids = torch.full((len(batch),), subject, dtype=torch.long, device=device)
        parts.append(atms(batch, ids).float().cpu())
    return torch.cat(parts).numpy()


def psd_features(eeg):
    """Multitaper power spectra of (n, 17, 250) EEG, flattened: the PSD feature of the released notebook."""
    from mne.time_frequency import psd_array_multitaper

    return np.stack([psd_array_multitaper(np.asarray(trial, dtype=np.float64), 250, adaptive=True,
                                          normalization="full", verbose=0)[0].ravel() for trial in eeg])


def similarity(features, target, rescale=True):
    """Cosine similarity, by default rescaled to [0, 1]: the SS of the paper. PSD features use the plain cosine."""
    features, target = np.atleast_2d(features).astype(np.float64), np.asarray(target, dtype=np.float64)
    cosine = features @ target / (np.linalg.norm(features, axis=1) * np.linalg.norm(target))
    return (1 + cosine) / 2 if rescale else cosine


def target_rank(features, target_index, target_features):
    """Rank (1 = best) of the true target among all candidate targets, for each row of features.

    Unlike SS, it stays informative when all EEG embeddings of a subject are close to each other.
    """
    a = np.atleast_2d(features).astype(np.float64)
    b = np.asarray(target_features, dtype=np.float64)
    scores = (a / np.linalg.norm(a, axis=1, keepdims=True)) @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T
    return 1 + (scores > scores[:, [target_index]]).sum(1)


class ClipEncoder:
    """OpenCLIP ViT-H-14 image embeddings, not normalized, as used by the IP-Adapter."""

    def __init__(self, weight, device):
        import open_clip

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-H-14", pretrained=str(weight))
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def images(self, batch):
        if not torch.is_tensor(batch):
            batch = torch.stack([self.preprocess(image) for image in batch])
        return self.model.encode_image(batch.to(self.device)).float()

    @torch.no_grad()
    def texts(self, texts):
        return self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
