# Encoding Pipeline

This directory contains the image-to-EEG encoding models. It includes source
code only. Datasets, feature arrays, checkpoints, pretrained weights, logs, and
generated results are not committed.

## Directory Layout

- `synthesizing_eeg_data/`: linearizing/end-to-end EEG encoding training,
  evaluation, correlation analysis, and experiment shell entrypoints.
- `dnn_feature_maps_extraction/`: unified visual feature-map extraction and
  PCA before EEG encoding.
- `pretrain_weights/`: local-only weight download target. Ignored by Git.
- `DNNs/`: local-only feature/PCA/result output target. Ignored by Git.

## Data And Weight Inputs

By default, paths are resolved in `synthesizing_eeg_data/encoding_config.py`.
Override them with environment variables when running on a new machine:

```bash
export DATASET_ROOT=/path/to/datasets
export EEG_DATA_DIR=/path/to/THINGS_EEG/Preprocessed_data_250Hz
export IMAGE_SET_DIR=/path/to/THINGS_EEG/images_set
export PRETRAIN_WEIGHTS_DIR=/path/to/pretrain_weights
export PROJECT_DIR=/path/to/output/DNNs
```

Expected EEG files are per subject, for example:

```text
$EEG_DATA_DIR/sub-01/preprocessed_eeg_training.npy
$EEG_DATA_DIR/sub-01/preprocessed_eeg_test.npy
```

The saved EEG dictionaries must include the preprocessed EEG arrays and metadata
used by `load_eeg_data`, including channel names and time values when available.

## Pretrained Visual Models

Run the unified helper to download the nine fixed Table 1 checkpoints into
`$PRETRAIN_WEIGHTS_DIR`:

```bash
python encoding/pretrain_weights/download_pretrain_weights.py \
  --output_dir "$PRETRAIN_WEIGHTS_DIR"
```

The downloader resumes `.part` files, verifies every byte count and SHA256,
skips already verified files, and writes `assets_manifest.json`. Re-run the
same command with `--verify_only` for an offline integrity audit. Source URLs,
versions, and locked hashes live in `pretrain_weights/weight_sources.json`.
The SynCLR entry is the official `google-research/syn-rep-learn` ViT-B/16
checkpoint; it is deliberately not the similarly named Google ImageNet-21k
ViT checkpoint.

The extraction code loads DINO, DINOv2, and SynCLR from these local locked
checkpoints and therefore does not fetch model weights at runtime. CORnet-S
requires the official `dicarlolab/CORnet` package code in the environment.

## Table 1 Reproduction

The fixed protocol and executable report tools are in
`table1_reproduction/`. First download the four official Gifford PCA feature
archives used by the main-candidate track:

```bash
python encoding/dnn_feature_maps_extraction/download_gifford_features.py \
  --project_dir "$PROJECT_DIR/main_candidate"
```

The downloader uses Figshare HTTP byte ranges instead of transferring the
8.9--13.4 GB archives in full, retries failed ranges, and skips already valid
outputs. It extracts only the `pretrained-True/layers-all` training/test PCA
files for AlexNet, ResNet50, CORnet-S, and MoCo, validates `16,540/200` rows
and at least 3,000 columns, then writes `gifford_feature_manifest.json` with
source and content hashes.

Local feature extraction records the exact ordered image-list hash. The
Transformer protocol uses blocks/resblocks 3, 6, 9, and 11; SynCLR uses token
mean. PCA uses `StandardScaler` followed by degree-4 polynomial `KernelPCA`,
saves 3,000 components, and OLS consumes the first 1,000.

Noise-ceiling regression and within-subject evaluation can be run with:

```bash
python encoding/table1_reproduction/compute_noise_ceilings.py \
  --eeg_data_dir "$EEG_DATA_DIR" \
  --output_dir encoding/table1_reproduction/reports \
  --enforce_regression

python encoding/table1_reproduction/run_ols_and_evaluate.py \
  --track main_candidate_gifford_official \
  --feature_root "$PROJECT_DIR/main_candidate" \
  --eeg_data_dir "$EEG_DATA_DIR" \
  --output_dir encoding/table1_reproduction/reports/main_candidate_gifford \
  --models alexnet resnet50 cornet_s moco
```

The evaluation resets seed `20200220` for every subject, uses 100 fixed 40/40
test-repetition splits, runs the legacy 256--704 ms audit, and then reports the
correct inclusive 60--500 ms window (tensor indices 15--125, 111 samples).
Synthetic and biological time axes are aligned independently before equality
is checked. See `table1_reproduction/protocol.json` for both the main-candidate
and all-nine local consistency-audit tracks.

For the local half of the main candidate, extract and reduce the five locked
Transformer models into a separate root, then evaluate them as one track:

```bash
for dnn in vit_b_32 openclip_vit_b_32 dino_vit_b_16 dino2_vit_b_14 synclr_vit_b_16; do
  python encoding/dnn_feature_maps_extraction/extract_feature_maps.py \
    --dnn "$dnn" --project_dir "$PROJECT_DIR/main_candidate" \
    --image_set_dir "$IMAGE_SET_DIR"
  python encoding/dnn_feature_maps_extraction/feature_maps_pca.py \
    --dnn "$dnn" --project_dir "$PROJECT_DIR/main_candidate" \
    --layers all --n_components 3000
done

python encoding/table1_reproduction/run_ols_and_evaluate.py \
  --track main_candidate_local_transformers \
  --feature_root "$PROJECT_DIR/main_candidate" \
  --eeg_data_dir "$EEG_DATA_DIR" \
  --output_dir encoding/table1_reproduction/reports/main_candidate_transformers \
  --models vit_b_32 openclip_vit_b_32 dino_vit_b_16 dino2_vit_b_14 synclr_vit_b_16
```

Repeat extraction/PCA for all nine models under a clean `local_audit` root and
evaluate with track name `consistency_audit_local_reextraction` for the uniform
audit. Per-image extraction is atomic and resumes by validating existing layer
files, which is important because full-token feature maps and exact KernelPCA
are intentionally compute- and storage-intensive.

After both tracks finish, assemble the confirmation-gate artifact by passing
each generated `summary.json` with repeated `--track_summary` arguments to
`table1_reproduction/assemble_performance_report.py`. Add `--require_complete`
to make missing main-candidate or local-audit models a hard error. The combined
JSON includes all weight/feature hashes, smoke results, per-subject values,
noise ceilings, protocol, Git commit, and the unchanged paper-source hash.

The reproduction scripts only write reports and synthetic EEG beneath the
selected output directory. They never edit the paper source or Table 1.

## Appendix Figures And Table A.5

Time-resolved accuracy of the nine linearizing models (Fig. A.7). Pass the
`synthetic` folder of every track; the 60--500 ms averages it prints must equal
Table 1:

```bash
python encoding/table1_reproduction/plot_timepoint_correlation.py \
  --synthetic_dirs encoding/table1_reproduction/reports/main_candidate_gifford/synthetic \
                   encoding/table1_reproduction/reports/main_candidate_transformers/synthetic \
  --eeg_data_dir "$EEG_DATA_DIR" \
  --output_dir outputs/fig_a7
```

Real and synthetic EEG of the end-to-end encoders (Table A.5, Figs. A.8--A.10):

```bash
python encoding/synthesizing_eeg_data/compare_synthetic_eeg.py \
  --synthetic_dir /path/to/synthetic_eeg \
  --eeg_data_dir "$EEG_DATA_DIR" \
  --output_dir outputs/table_a5
```

`--synthetic_dir` holds one file per subject, network and initialization, named
`sub-01_alexnet_pretrained-True_synthetic_eeg_test.npy`. The preprocessed
recordings and the encoder output store the 17 channels in different orders
(Pz, P3, P7, ... and O1, Oz, O2, ...). Always match them by `ch_names`, as this
script does, before comparing the two. The released CORnet-S encoders of both
initializations started from random weights (see `build_cornet_s` in
`end_to_end_encoding.py`).

## Minimal Run

From the repository root:

```bash
python encoding/dnn_feature_maps_extraction/extract_feature_maps.py \
  --dnn alexnet \
  --pretrained true \
  --project_dir "$PROJECT_DIR" \
  --image_set_dir "$IMAGE_SET_DIR"
```

```bash
bash encoding/synthesizing_eeg_data/train.sh \
  --sub 1 \
  --dnn alexnet \
  --subjects within \
  --pretrained true \
  --layers all \
  --brain_regions occipital_parietal \
  --n_components 1000
```

To reuse existing PCA features and run evaluation only:

```bash
bash encoding/synthesizing_eeg_data/train.sh --sub 1 --dnn alexnet --skip_pca --skip_train
```

The pipeline reports the resolved data, image, PCA, and output directories before
running. Treat missing files at that stage as setup failures rather than model
failures.

## Reproducibility Notes

- Boolean CLI flags use `true/false`, `1/0`, or `yes/no`.
- Encoding outputs are written below `$PROJECT_DIR/results`.
- PCA features are written below `$PROJECT_DIR/dnn_feature_maps_*`.
- The linearizing encoding path supports configurable brain regions, subject
  mode, PCA dimensions, and evaluation time window.
- Full reproduction requires the same dataset version, subject split, visual
  weights, PCA settings, random seed, and EEG preprocessing used in the paper.
