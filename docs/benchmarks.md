# Benchmarks

Run all commands from the repository root. Generation needs about 18 GB of GPU memory. Paths and folders are set as described in [Settings](generation.md#settings).

```bash
bash experiments/run_benchmark_offline_generation.sh
```

```bash
bash experiments/run_benchmark_heuristic_generation.sh
```

```bash
bash experiments/run_benchmark_total.sh
```

| Script | Compares |
|:-------|:---------|
| `run_benchmark_offline_generation.sh` | EEG guidance, target-image guidance and random generation, from one batch of images |
| `run_benchmark_heuristic_generation.sh` | The same three methods in a closed loop |
| `run_benchmark_total.sh` | Offline GP, closed loop, Bayesian optimization and CMA-ES |

The first two scripts give Table A.3. The upcoming version 4 of the paper updates its values with the [linear encoder](data.md) and `MINDPILOT_PARENT_SELECTION=value_raw`; there, the optimizer benchmark below also uses the linear encoder. Both scripts use the same 10 targets. The offline run fits the pseudo-model to 200 image-reward pairs (`MINDPILOT_OFFLINE_PAIRS`), or to the whole pool if it is smaller.
In the closed loop, `MINDPILOT_PARENT_SELECTION` sets how parents are drawn: `value` (default, Algorithm 2), `value_raw` (without the division in Eq. (3), see `--raw_scores` in [Generation](generation.md)) or `round_reward` (rewards of the last round only, as a control without value update).

Methods, number of targets and sample budget of the last one are set in [`benchmark_config_total.json`](../experiments/benchmark_config_total.json).
DDPO, DPOK and D3PO are off by default; set `"enabled": true` to run them. Together with other methods it needs more than 24 GB of GPU memory, because a second copy of SDXL is loaded. On a 24 GB card, enable one of them alone.
Select a GPU with `CUDA_VISIBLE_DEVICES`. Results go to `outputs/`.

**Image metrics (Table 2).** [`image_metrics.py`](../experiments/image_metrics.py) computes PixCorr, SSIM, AlexNet(2), AlexNet(5), Inception, CLIP and SwAV for one image per target. First run the [generation script](generation.md) for all 200 targets, then:

```bash
python experiments/image_metrics.py --images outputs/iclr2026
```

It compares the best image of every run (`best_reward.png`) with its target and adds the chance level. `--images` also takes a folder with 200 images in the order of the targets. `--random_search 1` adds a random search with 64 images for Subject 1, which needs the models of [`rerun_v4/`](../rerun_v4/README.md). The weights of the metric networks are downloaded on the first run. The supplementary table with 200 targets in the paper was made with `--raw_scores` in the generation script.

**Optimizer benchmark (Table A.4).** These scripts add the pool-selection control and score every method in the same way, on 5 new images per run:

```bash
python experiments/table_a4/run_search.py
```

```bash
python experiments/table_a4/run_ddpo.py
```

```bash
python experiments/table_a4/summarize.py
```

`run_search.py` runs pool selection, MindPilot, Bayesian optimization and CMA-ES. `algorithm2` is MindPilot (Closed-loop); `closed` is the older closed loop without the score table, kept for comparison. `run_ddpo.py` runs DDPO, DPOK and D3PO, each with two learning rates; `--methods` selects some of them. With the linear encoder, `MINDPILOT_ENCODER_DEVICE=cpu` keeps its 7 GB out of the GPU memory.
Together they take about 22 hours on one RTX 5090. An interrupted run continues where it stopped.
To use two GPUs, start each script twice with `--workers 2` and `--worker 0` or `--worker 1`.

On the same type of GPU, a rerun gives the same scores for every method except DDPO, DPOK and D3PO, whose training is not deterministic on the GPU.
In the paper's runs, the random photo crops before CLIP and the seed of CMA-ES were not fixed yet. Expect small differences from Table A.4 for pool selection, Bayesian optimization, CMA-ES and DDPO.
