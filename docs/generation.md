# Generation and search

Run all commands from the repository root. Generation needs about 18 GB of GPU memory. Prepare the [weights and data](data.md) first.

## Heuristic generation

Generate images whose predicted EEG matches that of a target image. One closed loop runs per target:

```bash
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py --start 0 --end 1
```

Without options, it runs all 200 targets with 10 rounds each. Use `--num_loops` to change the number of rounds.
Results go to `outputs/iclr2026/<time>/`.

After each round, the scores of all images are updated with Eqs. (1) and (2) of the paper, and the parents of the next round are drawn from the images evaluated so far with the probabilities of Eq. (3).
The update is in [`value_table.py`](../experiments/value_table.py); its options are `--alpha`, `--beta` and `--top_k`.
Before the softmax of Eq. (3), the code divides the scores by their standard deviation. Version 3 of the paper does not mention this step. Without it (`--raw_scores`), the probabilities stay close to uniform, because the scores start at 1/N and differ very little.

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

`run_benchmark_total.sh` takes its paths from its configuration file instead.
