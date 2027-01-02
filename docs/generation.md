# Generation and search

Run all commands from the repository root. Generation needs about 18 GB of GPU memory. Prepare the [weights and data](data.md) first.

## Heuristic generation

Generate images whose predicted EEG matches that of a target image. One closed loop runs per target:

```bash
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py --start 0 --end 1
```

Without options, it runs all 200 targets with 10 rounds each. Use `--num_loops` to change the number of rounds.
Results go to `outputs/iclr2026/<time>/`.
Its image pool is `test_images` without the target, as in the original script for all 200 targets. The five-target experiment of the paper (Fig. 4A) used the 600-image pool of the [interactive search](#interactive-search).

After each round, the scores of all images are updated with Eqs. (1) and (2) of the paper, and the parents of the next round are drawn from the images evaluated so far with the probabilities of Eq. (3).
The update is in [`value_table.py`](../experiments/value_table.py); its options are `--alpha`, `--beta` and `--top_k`.
Before the softmax of Eq. (3), the code divides the scores by their standard deviation. Version 3 of the paper does not mention this step. Without it (`--raw_scores`), the probabilities stay close to uniform, because the scores start at 1/N and differ very little.

### Image generator

Images come from SDXL-Lightning by default, as in the paper. SDXL-Turbo needs fewer steps and is faster:

```bash
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py --start 0 --end 1 --generator turbo
```

| Generator | Steps | Image size | Time per guided image (RTX 4090) | GPU memory |
|:--|:-:|:-:|:-:|:-:|
| `--generator lightning` (default) | 8 | 1024 × 1024 | 13.6 s | 17 GB |
| `--generator turbo` (default 4 steps) | 4 | 512 × 512 | 5.7 s | 15 GB |
| `--generator turbo --steps 2` | 2 | 512 × 512 | 3.4 s | 15 GB |
| `--generator turbo --steps 1` | 1 | 512 × 512 | 2.3 s | 15 GB |

A guided image takes 16 generated images: 15 guidance steps and the final one. Guidance starts once 50 images have been evaluated.

Both generators reach a similar score. In simulations with 10 subjects, three targets each and 64 images per run, the best image had a semantic similarity score (SS) of 0.841 with SDXL-Lightning, and 0.833, 0.837 and 0.844 with SDXL-Turbo at 4, 2 and 1 steps.

Both use the same VAE, text encoders, IP-Adapter and guidance.
The benchmarks always use SDXL-Lightning. Do not mix images of the two generators in one comparison.
The weights of SDXL-Turbo are for research and other non-commercial use; see its [license](https://huggingface.co/stabilityai/sdxl-turbo/blob/main/LICENSE.md).

## Interactive search

Search a fixed image pool for the target:

```bash
jupyter lab experiments/exp-interactive_search.ipynb
```

The pool has 50 categories with up to 12 images each and is not distributed with the code.
To rebuild such pools from the THINGS database, see [`rerun_v4/interactive_search.py`](../rerun_v4/interactive_search.py).
The first cell describes the folders to provide.
The search uses the same value update as the generation script. The outputs saved in the notebook come from an earlier update rule.

The other notebooks draw figures from our own result files. Replace the `/path/to/...` placeholders before use.

## Settings

| Variable | Default | Used by |
|:---------|:--------|:--------|
| `MINDPILOT_IMAGE_DIR` | `test_images` | Generation and benchmarks |
| `MINDPILOT_EEG_EMBED_DIR` | `data/clip_embed` | Generation and benchmarks |
| `MINDPILOT_ENCODING_MODEL` | `checkpoints/encoding/...` | Generation and benchmarks |
| `MINDPILOT_EEG_ENCODER` | `checkpoints/eeg_encoder/...` | Generation, benchmarks and server |
| `MINDPILOT_OUTPUT_DIR` | `outputs/...`, `server/outputs/...` | Generation, benchmarks and server |
| `MINDPILOT_IMAGE_SET_DIR` | `test_images` | Server |
| `MINDPILOT_TARGET_IMAGE` | `test_images/00131_pear_pear_01b.jpg` | Server |
| `MINDPILOT_NUM_LOOPS` | `10` | Server |
| `MINDPILOT_GENERATOR` | `lightning` (or `turbo`) | Generation and server; same as `--generator` |
| `MINDPILOT_GENERATOR_STEPS` | `8` for `lightning`, `4` for `turbo` | Generation and server; same as `--steps` |

`run_benchmark_total.sh` takes its paths from its configuration file instead.
