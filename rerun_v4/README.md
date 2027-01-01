# Simulations with matched budgets

This folder trains the encoders and ATM from scratch and compares search strategies that all evaluate the same number of images. It does not use the released checkpoints.

For one subject, target and seed, every condition starts from the same random images. The pool is the 200 THINGS-EEG2 test images without the target, no pool image is evaluated twice, and a generated image counts as one evaluation. A default run evaluates 64 images: 46 from the pool and 18 generated.

## Encoders

The default is the **linearizing encoder** of Table 1: features of all layers of a fixed network, standardization, kernel PCA (polynomial of degree 4, first 1,000 components), linear regression. AlexNet (`alexnet_linear`) steers the search. ResNet-50 (`resnet50_linear`) scores the images again afterwards as a held-out encoder and never steers anything.

- [`linear_encoder.py`](linear_encoder.py) keeps the transformation itself, so it can score new images. The code in [`encoding/`](../encoding/README.md) only stores the components of the THINGS images.
- Kernel PCA is computed once per network and shared by all subjects.
- Scoring a new image needs the features of all training images: about 7 GB for AlexNet (kept on the GPU) and 50 GB for ResNet-50 (read from disk in blocks).
- To use end-to-end fine-tuned encoders instead, set `encoders` in [`config.json`](config.json) to `alexnet` and `resnet50`, and choose a new `output_dir`.

## Conditions

| Condition | What it does | Question |
|---|---|---|
| `random_search` | Random pool images only | Is a gain only due to seeing more images? |
| `evolution` | Retrieval and crossover, no pseudo-model | Does closed-loop selection help on its own? |
| `algorithm2` | Full method: score table and GP guidance, from the 10th image on | Does the method work? |
| `mindpilot` | `algorithm2` without the score table | Does the score table add anything? |
| `offline` | Fits the GP once on 46 random images, then generates 18 | Is the closed loop better than one-shot generation? |
| `target_image` | `mindpilot`, rewarded by the CLIP similarity to the target image | Reference that knows the target image |

`target_image` optimizes CLIP similarity, so it is **not** an upper bound of the EEG similarity.

### Open loop against closed loop

In `offline` the GP has seen 46 images when generation starts, whereas `algorithm2` starts generating after 10. These conditions remove that difference. They begin with the same 46 pool images as `offline`:

| Condition | Images generated | GP | Start of each batch of 2 |
|---|---|---|---|
| `offline`, `open_long` | 18, 100 | Fitted once | Noise |
| `warm_update`, `update_long` | 18, 100 | Fitted again after every batch | Noise |
| `warm_loop`, `loop_long` | 18, 100 | Fitted again after every batch | Crossover of images drawn from the score table |

`random_long` is random search with the same number of images as the long runs.

### Other conditions

These were used to develop and check the method and are not part of the main comparison:

- `algorithm2_std`: `algorithm2`, with the scores divided by their standard deviation before the softmax. This is the default of [`experiments/value_table.py`](../experiments/value_table.py); `algorithm2` itself does not divide.
- `mindpilot_late_gp`: GP guidance only after 50 images.
- `mindpilot_tuned`, `evolution_zscore`: rewards are standardized before parents are drawn. `mindpilot_tuned` also subtracts the mean reward before fitting the GP.
- `algorithm2_zreward`: `algorithm2` with standardized rewards for the GP, for spectral targets, whose similarities are all close to 1.
- `screen_clip`, `screen_low`, `screen_pool_clip`, `screen_pool_low`: the GP ranks candidate images instead of giving a gradient, and only the best candidates are evaluated. Its input is the CLIP embedding or five low-level image statistics. `screen_pool_*` generate no images.
- `rank_long`: `screen_low` over 300 rounds: 46 random pool images, then 600 generated images. `rank_long_clip` uses the CLIP embedding instead, `rank_long_open` fits the GP only once, `evolution_long` has no GP. `random_pool` draws pool images until all 199 are used.
- `value_search`: Algorithm 1, pool images only.
- `value_evolution`, `mindpilot_value` and their `*_poolref` versions: an earlier score table, with rewards scaled to [-1, 1] and α = 0.1, β = 0.05, as in the first release of the interactive search notebook. `*_poolref` scales by all pool images seen so far instead of the current round.

### Targets

- `synthetic`: the EEG that the AlexNet encoding model predicts for the target image.
- `real`: the recorded average response to the target image.
- `psd`: as `synthetic`, but compared by power spectra (multitaper, 17 channels × 126 frequencies, plain cosine) instead of ATM. The power spectra of any two photos already have a similarity of about 0.96–0.99, so look at the ranks as well.
- `logpsd`: as `psd`, with log spectra minus their average over the pool.

## Setup

1. Install the packages of the [main README](../README.md).
2. Copy `paths.example.json` to `paths.json` and fill it in. Git ignores this file.
3. Get the weights: SDXL-base (fp16), IP-Adapter `ip-adapter_sdxl_vit-h.safetensors`, OpenCLIP ViT-H-14, AlexNet and ResNet-50 from torchvision, and `sdxl_lightning_8step_unet.safetensors` from [ByteDance/SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning) (5.14 GB, SHA-256 `471d8260fda0b17b8906feb24573ce64933d4b6b99ba7a1fa43ca051b994e869`).
4. `vae_dir` may be `null`. The VAE of SDXL-base is then used in float32.

This lists everything that is missing:

```bash
python rerun_v4/run.py check --mode main
```

## Run

One process per GPU on one machine. Start with the smoke test:

```bash
bash rerun_v4/run_all.sh smoke
```

```bash
bash rerun_v4/run_all.sh main
```

| Mode | Size | Purpose |
|---|---|---|
| `smoke` | 1 subject, 2 targets, 3 rounds, 1 training epoch | Checks that everything runs. The numbers mean nothing |
| `pilot`, `psd_pilot` | Subject 1, 10 targets, 3 seeds | Choices made before the main experiment, on other targets |
| `main` | 10 subjects, 10 targets, 3 seeds | Main comparison |
| `eq3` | 10 subjects, 10 targets, 1 seed | `algorithm2_std` |
| `turbo` | As `eq3` | SDXL-Turbo with 4 steps instead of SDXL-Lightning. Set `turbo_unet` in `paths.json` |
| `screen` | As `main`, targets `psd` and `logpsd` | Ranking instead of gradients |
| `screen_sem` | 10 subjects, 10 targets, 1 seed | Ranking for semantic targets |
| `warm` | As `main` | `warm_update` and `warm_loop` |
| `long` | 10 subjects, 10 targets, 1 seed | Open and closed loop over 100 generated images |
| `psd_long`, `psd_long_controls` | 10 subjects, 3 of the 10 targets each, 1 seed | Ranking for `logpsd` over 600 generated images |

- Environment variables: `PYTHON` (interpreter), `GPUS` (for example `GPUS="0 3"`, default all), `LOG_DIR`.
- Run the same command again after an interruption. Finished runs are skipped.
- After a change of `config.json`, the scripts refuse to mix old and new results. Choose a new `output_dir` or remove the old results.
- All modes share the trained models.
- Disk: about 57 GB of features. If the data are on a network drive, copy `models/linear/resnet50/features.npy` to a local folder as `resnet50/features.npy` and set `MINDPILOT_FEATURE_CACHE` to that folder.

## Results

In `<output_dir>/<mode>/summary/`. Modes without a random search (`eq3`, `turbo`, `screen_sem`, `warm`, `psd_long_controls`) only give scores; compare them with the runs of `main`, `screen` or `psd_long`.

| File | Content |
|---|---|
| `summary.txt` | Main numbers |
| `closed_loop_*.pdf` | Best score against the number of images |
| `final_*.csv`, `comparisons_*.csv` | Final scores and paired comparisons |
| `mean_per_round.csv` | Mean score of all images of a round |
| `models.csv` | Accuracy of the encoders and of ATM |

All scores belong to the image with the highest reward so far:

- `ss`: similarity score, (1 + cos) / 2. For `psd` targets, the plain cosine.
- `rank`: rank of the target among the 200 test images, 1 is best.
- `heldout`, `heldout_rank`: the same scores from a ResNet-50 encoding model with its own ATM, which the search never uses. They show whether a gain in `ss` is specific to the AlexNet model.
- `clip`: CLIP similarity to the target image.

## Other scripts

**Interactive search.** [`interactive_search.py`](interactive_search.py) compares Algorithm 1 with random drawing on fixed pools built from the THINGS database: the 200 test concepts in 4 pools of 50, with up to 12 images each. Set `things` in `paths.json` to the THINGS image folder.

```bash
python rerun_v4/interactive_search.py --prepare --out outputs/search_things
```

```bash
python rerun_v4/interactive_search.py --subject 1 --out outputs/search_things
```

```bash
python rerun_v4/interactive_search.py --summarize --out outputs/search_things
```

The second command runs once per subject and needs no GPU. `--variant` selects a control: `with_target`, `recorded` or `shuffled`.

**Pseudo-models.** [`estimators.py`](estimators.py) compares guidance by a GP, ridge regression and a small MLP, as in Fig. 4B. The original script was not kept, so this is a new implementation.

```bash
python rerun_v4/estimators.py --out outputs/estimators
```

```bash
python rerun_v4/estimators.py --summarize --out outputs/estimators
```

**Two-way identification.** [`two_way.py`](two_way.py) tests whether the best image of a run is closer to its own target than to another test image (chance is 0.5). It is the CLIP metric of Table 2 and uses OpenAI CLIP ViT-L/14, not the ViT-H-14 of the image generator. The weights are downloaded on the first run; to use a local file, set `clip_vitl14_weight` in `paths.json`.

```bash
python rerun_v4/two_way.py
```

**PSD targets.** [`psd_analysis.py`](psd_analysis.py) shows why power spectra are a harder target than semantic features: the spectra of the 200 test images, their similarity, and how well a GP predicts the scores of unseen images. It needs the trained models but no GPU, and takes less than a minute.

```bash
python rerun_v4/psd_analysis.py
```

## Tests

No data, weights or GPU needed:

```bash
python -m unittest discover -s rerun_v4/tests
```
