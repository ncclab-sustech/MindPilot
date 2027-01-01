"""The linear encoder of Table 1, usable on new images.

Fixed network features -> standardization -> kernel PCA (polynomial, degree 4) -> linear regression.

encoding/ computes the same model but stores only the components of the THINGS-EEG2 images. The closed
loop also has to score generated images, which needs the transform itself: the kernel between a new image
and all training images. The standardized training features are therefore kept on disk (float16: 7 GB for
AlexNet, 50 GB for ResNet-50). The kernel PCA does not depend on the subject.
"""

import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parent.parent
GPU_CACHE_BYTES = 8e9  # smaller feature files stay on the GPU, larger ones are streamed from the page cache
SHARED = {}  # feature file and device -> its blocks: all encoders of one network use the same 7 GB


def load_backbone(name, weights, device):
    """The networks and layers of Table 1 (encoding/dnn_feature_maps_extraction/extract_feature_maps.py)."""
    sys.path.insert(0, str(ROOT / "encoding/dnn_feature_maps_extraction"))
    from extract_feature_maps import AlexNetFeatures, ResNetFeatures

    network = AlexNetFeatures(pretrained=False) if name == "alexnet" else torchvision.models.resnet50(weights=None)
    if weights:
        network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return (network if name == "alexnet" else ResNetFeatures(network)).to(device).eval()


@torch.no_grad()
def layer_features(network, batch):
    """All layers of normalized images, flattened and appended: (n, features)."""
    return torch.cat([layer.flatten(1) for layer in network(batch.contiguous())], 1).float()


# --------------------------------------------------------------------------- kernel PCA

def basis_files(folder):
    return Path(folder) / "features.npy", Path(folder) / "basis.pt"


def local_copy(folder):
    """features.npy, or its copy <MINDPILOT_FEATURE_CACHE>/<network>/features.npy on a faster disk."""
    path = basis_files(folder)[0]
    cache = os.environ.get("MINDPILOT_FEATURE_CACHE")
    if cache:
        copy = Path(cache) / Path(folder).name / path.name
        if copy.exists():
            if copy.stat().st_size != path.stat().st_size:
                raise ValueError(f"{copy} is not a complete copy of {path}")
            return copy
    return path


def fit_basis(network, images, indices, folder, settings, device, batch_size=128, block_values=1e9):
    """Standardization and kernel PCA on images[indices]. Returns the variance share of the kept components."""
    import common  # not at the top: experiments/table_a4 uses this encoder too and has its own common.py

    indices = np.sort(indices)

    def batches():
        for i in range(0, len(indices), batch_size):
            yield layer_features(network, common.normalize_images(images[indices[i:i + batch_size]], device))

    total = squares = 0
    for values in batches():
        values = values.double()
        total, squares = total + values.sum(0), squares + (values ** 2).sum(0)
    mean, power = total / len(indices), squares / len(indices)
    variance = power - mean ** 2
    # Constant features stay 0, as in scikit-learn's StandardScaler
    scale = torch.where(variance <= 1e-12 * power, 1.0, variance.clamp(min=0).sqrt()).float()
    mean, shape = mean.float(), (len(indices), len(mean))

    features_path, basis_path = basis_files(folder)

    def save_features(tmp):
        with open(tmp, "wb") as handle:
            np.lib.format.write_array_header_1_0(
                handle, {"descr": "<f2", "fortran_order": False, "shape": shape})
            for values in batches():
                handle.write(((values - mean) / scale).half().cpu().numpy().tobytes())

    common.write_atomic(features_path, save_features)
    features = np.load(features_path, mmap_mode="r")
    products = torch.zeros((shape[0], shape[0]), dtype=torch.float64, device=device)
    width = max(1, int(block_values // shape[0]))
    for start in range(0, shape[1], width):
        block = torch.from_numpy(np.array(features[:, start:start + width])).to(device).float()
        products += block @ block.T
        del block
    kernel = (products / shape[1] + 1) ** settings["degree"]
    del products
    column_mean = kernel.mean(0)
    kernel -= column_mean + column_mean[:, None] - column_mean.mean()
    explained = kernel.diagonal().sum()
    values, vectors = torch.linalg.eigh(kernel)
    count = settings["n_components"]
    values, vectors = values[-count:].flip(0), vectors[:, -count:].flip(1)
    if values[-1] <= 0:
        raise ValueError(f"The kernel has fewer than {count} positive eigenvalues")
    basis = {"mean": mean, "scale": scale, "column_mean": column_mean, "values": values, "vectors": vectors}
    basis = {name: value.cpu() for name, value in basis.items()}
    basis.update(indices=torch.from_numpy(indices), degree=settings["degree"])
    common.write_atomic(basis_path, lambda tmp: torch.save(basis, tmp))
    return float(values.sum() / explained)


def training_components(basis):
    """Components of the training images, the regressors of Table 1: (images, components)."""
    return basis["vectors"] * basis["values"].sqrt()


def fit_regression(basis, eeg):
    """Least squares of eeg (images, outputs) on the components, which are centered and orthogonal."""
    eeg = torch.as_tensor(eeg, dtype=torch.float64)
    return {"beta": training_components(basis).T @ eeg / basis["values"][:, None], "intercept": eeg.mean(0)}


class LinearEncoder:
    """Normalized images -> (n, 17 x 250), like the end-to-end networks."""

    def __init__(self, network, folder, regression, device):
        features_path, basis_path = local_copy(folder), basis_files(folder)[1]
        basis = torch.load(basis_path, map_location="cpu", weights_only=True)
        self.network, self.device, self.degree = network, device, basis["degree"]
        self.mean, self.scale = basis["mean"].to(device), basis["scale"].to(device)
        self.column_mean = basis["column_mean"].to(device)
        # components @ beta, written in terms of the kernel with the training images
        weights = basis["vectors"] / basis["values"].sqrt() @ regression["beta"]
        self.weights, self.intercept = weights.to(device), regression["intercept"].to(device)
        self.features = np.load(features_path, mmap_mode="r")
        self.rows = max(1, int(2.5e8 // self.features.shape[1]))
        self.cache = None
        if self.features.nbytes < GPU_CACHE_BYTES:
            key = (str(Path(features_path).resolve()), os.stat(features_path).st_mtime_ns, str(self.mean.device))
            if key not in SHARED:
                SHARED[key] = [block.to(device) if self.mean.is_cuda else block.float() for block in self._read()]
            self.cache = SHARED[key]

    def _read(self, workers=4, ahead=8):
        """Blocks of training images, read ahead by a few threads."""
        def load(start):
            return torch.from_numpy(np.array(self.features[start:start + self.rows]))

        with ThreadPoolExecutor(workers) as pool:
            waiting = deque()
            for start in range(0, len(self.features), self.rows):
                waiting.append(pool.submit(load, start))
                if len(waiting) > ahead:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()

    @torch.no_grad()
    def __call__(self, batch):
        values = (layer_features(self.network, batch) - self.mean) / self.scale
        products = torch.cat([values @ block.to(self.device).float().T for block in self.cache or self._read()], 1)
        kernel = (products.double() / values.shape[1] + 1) ** self.degree
        kernel = kernel - kernel.mean(1, keepdim=True) - self.column_mean + self.column_mean.mean()
        return (self.intercept + kernel @ self.weights).float()
