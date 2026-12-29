"""
Put the files that the experiments expect at their default paths (subject 1):

    checkpoints/encoding/sub-01/alexnet/model_state_dict.pt                       image -> EEG encoder
    checkpoints/eeg_encoder/sub-01/ATM_S_reconstruction_scale_0_1000_40.pth       EEG -> CLIP-space feature
    test_images/<concept folder>_<file name>                                      200 THINGS-EEG2 test images
    data/clip_embed/<image name>_embed.pt                                         target EEG feature of each image

The target feature of an image is the ATM-S feature of the EEG that the encoder predicts for it.

    python experiments/prepare_assets.py

Files that already exist are kept. Set HF_ENDPOINT to use a Hugging Face mirror.
"""

import argparse
import os
import re
import shutil
import sys
import tarfile
import zipfile

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SUBJECT = "sub-01"
NUM_IMAGES = 200

WEIGHTS_REPO = "LidongYang/Mindpilot"
ENCODING_MODEL = (
    f"encoding_models_checkpoints/{SUBJECT}/synthetic_eeg_data/encoding-end_to_end/dnn-alexnet/"
    "modeled_time_points-all/pretrained-True/lr-1e-05__wd-0e+00__bs-064/model_state_dict.pt",
    f"checkpoints/encoding/{SUBJECT}/alexnet/model_state_dict.pt",
)
EEG_ENCODER = (
    f"sub_model/{SUBJECT}/diffusion_alexnet/pretrained_True/gene_gene/ATM_S_reconstruction_scale_0_1000_40.pth",
    f"checkpoints/eeg_encoder/{SUBJECT}/ATM_S_reconstruction_scale_0_1000_40.pth",
)

IMAGES_REPO, IMAGES_FILE = "LidongYang/EEG_Image_decode", "images_set.tar.gz"
TEST_IMAGE = re.compile(r"(?:^|/)test_images/(\d{5}_[^/]+)/([^/]+\.(?:jpg|jpeg|png))$", re.IGNORECASE)


def write_atomic(path, write):
    """Call write(temporary path), then rename, so that an interrupted run leaves no broken file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".part"
    write(temporary)
    os.replace(temporary, path)


def fetch_weights():
    from huggingface_hub import hf_hub_download

    for remote, local in (ENCODING_MODEL, EEG_ENCODER):
        path = os.path.join(PROJECT_ROOT, local)
        if os.path.isfile(path):
            print(f"kept        {local}")
            continue
        source = hf_hub_download(WEIGHTS_REPO, remote, repo_type="dataset")
        write_atomic(path, lambda tmp: shutil.copyfile(source, tmp))
        print(f"downloaded  {local}")


def iter_test_images(source):
    """Yield (flat file name, bytes) for each test image in a folder, .zip or .tar archive"""
    if os.path.isdir(source):
        for root, _, files in os.walk(source):
            for name in files:
                path = os.path.join(root, name)
                match = TEST_IMAGE.search(os.path.abspath(path).replace(os.sep, "/"))
                if match:
                    with open(path, "rb") as f:
                        yield "_".join(match.groups()), f.read()
    elif zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                match = TEST_IMAGE.search(name)
                if match:
                    yield "_".join(match.groups()), archive.read(name)
    else:
        with tarfile.open(source, "r|*") as archive:
            for member in archive:
                match = TEST_IMAGE.search(member.name)
                if match and member.isfile():
                    yield "_".join(match.groups()), archive.extractfile(member).read()


def list_images(image_dir):
    if not os.path.isdir(image_dir):
        return []
    return sorted(f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def prepare_images(image_dir, source):
    if len(list_images(image_dir)) == NUM_IMAGES:
        print(f"kept        {NUM_IMAGES} images in test_images/")
        return
    if source is None:
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(IMAGES_REPO, IMAGES_FILE, repo_type="dataset")

    for name, data in iter_test_images(source):
        def write(tmp):
            with open(tmp, "wb") as f:
                f.write(data)
        write_atomic(os.path.join(image_dir, name), write)

    count = len(list_images(image_dir))
    if count != NUM_IMAGES:
        raise SystemExit(
            f"test_images/ has {count} images, expected {NUM_IMAGES}. The source must contain "
            "test_images/<number>_<concept>/<image>, as in the THINGS-EEG2 image set."
        )
    print(f"extracted   {count} images to test_images/")


def prepare_target_features(image_dir, embed_dir):
    names = list_images(image_dir)
    outputs = [os.path.join(embed_dir, os.path.splitext(name)[0] + "_embed.pt") for name in names]
    if all(os.path.isfile(path) for path in outputs):
        print(f"kept        {len(outputs)} target features in data/clip_embed/")
        return

    import torch
    from model.ATMS_retrieval import ATMS, get_eeg_features
    from model.utils import generate_eeg, load_model_encoder, preprocess_image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_model_encoder(os.path.join(PROJECT_ROOT, ENCODING_MODEL[1]), device)
    checkpoint = torch.load(os.path.join(PROJECT_ROOT, EEG_ENCODER[1]), map_location=device, weights_only=False)
    eeg_model = ATMS()
    eeg_model.load_state_dict(checkpoint["eeg_model_state_dict"])

    for name, path in zip(names, outputs):
        image = preprocess_image(os.path.join(image_dir, name), device)
        eeg = torch.tensor(generate_eeg(encoder, image, device)).unsqueeze(0)
        with torch.no_grad():
            feature = get_eeg_features(eeg_model, eeg, device, SUBJECT).cpu()
        write_atomic(path, lambda tmp: torch.save(feature, tmp))
    print(f"computed    {len(outputs)} target features in data/clip_embed/")


def main():
    parser = argparse.ArgumentParser(
        description="Download the subject 1 weights and test images, and compute the target EEG features."
    )
    parser.add_argument(
        "--images",
        help="local THINGS-EEG2 image set (folder, .zip or .tar.gz); default: download it (778 MB)",
    )
    args = parser.parse_args()

    image_dir = os.path.join(PROJECT_ROOT, "test_images")
    embed_dir = os.path.join(PROJECT_ROOT, "data", "clip_embed")
    fetch_weights()
    prepare_images(image_dir, args.images)
    prepare_target_features(image_dir, embed_dir)
    print("All files are ready.")


if __name__ == "__main__":
    main()
