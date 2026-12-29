<div align="center">

<h1>MindPilot</h1>

<h3>Closed-loop Visual Stimulation Optimization for Brain Modulation with EEG-guided Diffusion</h3>

[![Paper](https://img.shields.io/badge/Paper-ICLR%202026-blue.svg)](https://openreview.net/forum?id=7jdmXx869Q)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MITNC--1.0-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/🤗%20Checkpoints-MindPilot-yellow.svg)](https://huggingface.co/datasets/LidongYang/Mindpilot)

---

</div>

> [!NOTE]
> This is the **`develop`** branch, with the corrected and reorganized code. The first release stays on [`main`](https://github.com/ncclab-sustech/MindPilot/tree/main). See [what changed](#-changes-from-main).
> Table and figure numbers in this repository refer to version 3 of the [arXiv paper](https://arxiv.org/abs/2602.10552v3).

## 📰 News

- 🔧 **2026.12.29**: We add the `develop` branch with [corrected code](#-changes-from-main) and [simulations with matched budgets](rerun_v4/README.md).
- 🧠 **2026.06.19**: We add the [encoding](encoding/README.md) directory for training proxy models.
- 🚀 **2026.03.08**: We update the codebase and [Hugging Face](https://huggingface.co/datasets/LidongYang/Mindpilot) resources.
- 📄 **2026.02.11**: We upload the [arXiv](https://arxiv.org/abs/2602.10552) paper and release the [code repository](https://github.com/ncclab-sustech/MindPilot).
- 🎉 **2026.01.26**: Our paper is accepted to [ICLR 2026](https://openreview.net/forum?id=7jdmXx869Q).

## 📖 Overview

We propose **MindPilot**, which employs a simple black-box optimization approach to achieve EEG-guided closed-loop visual stimulation optimization (supporting offline learning data and experience replay) for regulating the brain activity of subjects. This paper addresses three problems: high-noise non-invasive brain signals; the non-differentiability of brain input and output; and the variability of brain activity states.

<!-- ### ✨ Key Features

- 🔄 **Closed-loop Optimization**: Real-time EEG feedback for iterative visual stimuli refinement
- 🎨 **Diffusion-based Generation**: Leveraging state-of-the-art diffusion models for high-quality image generation
- 🧪 **Two Optimization Strategies**: 
  - Interactive Search: Evolutionary search in the latent space
  - Heuristic Generation: Gradient-based optimization with EEG guidance
- 🧠 **Multiple Brain Features**: Support for EEG latent features, PSD features, and custom brain signals
- 📊 **Comprehensive Validation**: Tested on multiple emotion datasets (THINGS-EEG2, ArtPhoto, GAPED, EmoSet)
- 🖥️ **Real-time Deployment**: Client-server architecture for online human experiments

--- -->

## 🎯 Conceptualization

<div align="center">
<img src="fig-conceptualization.png" alt="Conceptualization" width="90%"/>
<p><i>The conceptualization of MindPilot: Closed-loop optimization of visual stimuli using EEG feedback</i></p>
</div>

---

## 🏗️ Architecture

<div align="center">
<img src="fig-framework.png" alt="Framework" width="90%"/>
<p><i>Overall architecture of MindPilot framework</i></p>
</div>

---

## 🔧 Changes from `main`

**Encoding models** ([`encoding/`](encoding/README.md))

- End-to-end training reads the training recordings of all 16,540 images. On `main`, a debugging setting was left in, which loaded the test recordings of 200 images instead.
- EEG and time axis are aligned before the 60–500 ms window is taken, and channels are matched by name. On `main`, the 300-point time axis was applied to 250-point recordings, which shifted the window.
- Correlations are averaged over 100 random splits of the test repetitions instead of 10.
- New: scripts for Table 1 with fixed weights, noise ceilings and checks ([`encoding/table1_reproduction/`](encoding/table1_reproduction)).

**Closed loop** ([`experiments/`](experiments))

- The score table of Algorithms 1 and 2 is implemented in one place, [`value_table.py`](experiments/value_table.py), and used by interactive search, generation and benchmarks. On `main`, the generation script drew the parents by the rewards of the last round only.
- Pool retrieval returns the images it selected. On `main`, the generation script did not map the index back after removing used images, and loaded other images.
- With EEG guidance, pool retrieval starts from the current parents. In the benchmark scripts on `main`, it started from the target image, which the method must not know.
- Crossover no longer overwrites its parents.
- Benchmark: BO and CMA-ES search over embeddings of realistic length and use the given seed; DDPO samples with noise, which its gradient needs.

**Setup and real-time experiment**

- [`prepare_assets.py`](experiments/prepare_assets.py) downloads and prepares all inputs. The packages are listed in [`requirements.txt`](requirements.txt).
- Server and client take their settings from the command line, start without errors and also run without EEG hardware.

**New simulations** ([`rerun_v4/`](rerun_v4/README.md)): encoders trained from scratch, the same number of images for every method, and a second encoder that scores the results independently.

---

## 🛠️ Installation

Linux with an NVIDIA GPU and conda:

```bash
git clone -b develop https://github.com/ncclab-sustech/MindPilot.git
cd MindPilot
bash setup.sh
conda activate MindPilot
```

`setup.sh` creates a Python 3.10 environment and installs [`requirements.txt`](requirements.txt).
`conda env create -f environment.yml` does the same.

For GeForce RTX 50 series cards, install a newer PyTorch afterwards, because 2.5.0 does not support them:

```bash
pip install torch==2.8.0 torchvision==0.23.0
```

---

## 📦 Weights & Data

This downloads the subject 1 weights and the 200 THINGS-EEG2 test images, and computes the EEG feature of each target image:

```bash
python experiments/prepare_assets.py
```

If you already have the THINGS-EEG2 image set, add `--images /path/to/images_set` (folder, `.zip` or `.tar.gz`) to skip the 778 MB image download.

| Created | Content |
|:--------|:--------|
| `checkpoints/encoding/sub-01/alexnet/model_state_dict.pt` | Image-to-EEG encoder (end-to-end fine-tuned AlexNet) |
| `checkpoints/eeg_encoder/sub-01/ATM_S_reconstruction_scale_0_1000_40.pth` | ATM-S, EEG to CLIP-space feature |
| `test_images/` | 200 test images in one folder |
| `data/clip_embed/` | Target EEG feature of each test image |

The generation scripts also fetch SDXL, SDXL-Lightning, IP-Adapter and OpenCLIP ViT-H-14 from Hugging Face on their first run (about 20 GB in total).
Set `HF_ENDPOINT` to use a mirror for all of these downloads.

Weights for the other subjects are in the same dataset, 🤗 [LidongYang/Mindpilot](https://huggingface.co/datasets/LidongYang/Mindpilot).

**Linear encoder.** The released encoder is a pretrained AlexNet with a linear output layer, fine-tuned as a whole. It is not the linearizing AlexNet of Table 1, whose network is fixed. To use the latter, train it with [`rerun_v4/`](rerun_v4/README.md), replace the two checkpoints above by links to `<output_dir>/models/encoder/sub-01_alexnet_linear.pt` and `<output_dir>/models/atms/sub-01_alexnet_linear.pt`, delete `data/clip_embed/` and run `prepare_assets.py` again. The scripts detect the encoder type. It needs 7 GB more GPU memory.

### External datasets

| Dataset | Description | Download |
|:-------:|:------------|:---------|
| **THINGS-EEG2** | Natural images with EEG responses | [OSF](https://osf.io/3jk45/) |
| **ArtPhoto** | Artistic photographs with emotion ratings | [ImageEmotion](https://www.imageemotion.org) |
| **GAPED** | Geneva Affective Picture Database | [UNIGE](https://www.unige.ch/cisa/research/materials-and-online-research/research-material/) |
| **EmoSet** | Large-scale emotion dataset | [VCC Tech](https://vcc.tech/EmoSet) |

---

## 🎓 Usage

Run all commands from the repository root. Generation needs about 18 GB of GPU memory.

### 1. Heuristic Generation

Generate images whose predicted EEG matches that of a target image. One closed loop runs per target:

```bash
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py --start 0 --end 1
```

Without options, it runs all 200 targets with 10 rounds each. Use `--num_loops` to change the number of rounds.
Results go to `outputs/iclr2026/<time>/`.

After each round, the scores of all images are updated with Eqs. (1) and (2) of the paper, and the parents of the next round are drawn from the images evaluated so far with the probabilities of Eq. (3).
The update is in [`value_table.py`](experiments/value_table.py); its options are `--alpha`, `--beta` and `--top_k`.
Before the softmax of Eq. (3), the code divides the scores by their standard deviation. Version 3 of the paper does not mention this step. Without it (`--raw_scores`), the probabilities stay close to uniform, because the scores start at 1/N and differ very little.

### 2. Benchmarks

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

The first two scripts give Table A.3. Both use the same 10 targets. The offline run fits the pseudo-model to 200 image-reward pairs (`MINDPILOT_OFFLINE_PAIRS`), or to the whole pool if it is smaller.
In the closed loop, `MINDPILOT_PARENT_SELECTION` sets how parents are drawn: `value` (default, Algorithm 2), `value_raw` (see `--raw_scores` above) or `round_reward` (rewards of the last round only, as a control without value update).

Methods, number of targets and sample budget of the last one are set in [`benchmark_config_total.json`](experiments/benchmark_config_total.json).
DDPO is off by default; set `"enabled": true` to run it. Together with other methods it needs more than 24 GB of GPU memory, because a second copy of SDXL is loaded. On a 24 GB card, enable DDPO alone.
DPOK and D3PO are listed in the file but not implemented.
Select a GPU with `CUDA_VISIBLE_DEVICES`. Results go to `outputs/`.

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

`run_search.py` runs pool selection, MindPilot, Bayesian optimization and CMA-ES. `algorithm2` is MindPilot (Closed-loop); `closed` is the older closed loop without the score table, kept for comparison. `run_ddpo.py` runs DDPO with two learning rates.
Together they take about 9 hours on one RTX 5090. An interrupted run continues where it stopped.
To use two GPUs, start each script twice with `--workers 2` and `--worker 0` or `--worker 1`.

On the same type of GPU, a rerun gives the same scores for every method except DDPO, whose training is not deterministic on the GPU.
In the paper's runs, the random photo crops before CLIP and the seed of CMA-ES were not fixed yet. Expect small differences from Table A.4 for pool selection, Bayesian optimization, CMA-ES and DDPO.

### 3. Interactive Search

Search a fixed image pool for the target:

```bash
jupyter lab experiments/exp-interactive_search.ipynb
```

The pool has 50 categories with up to 12 images each and is not distributed with the code.
To rebuild such pools from the THINGS database, see [`rerun_v4/interactive_search.py`](rerun_v4/interactive_search.py).
The first cell describes the folders to provide.
The search uses the same value update as the generation script. The outputs saved in the notebook come from an earlier update rule.

The other notebooks draw figures from our own result files. Replace the `/path/to/...` placeholders before use.

### 4. EEG Encoding Models

[`encoding/`](encoding/README.md) extracts DNN features, trains the linearizing encoding models of Table 1 and evaluates them.
It needs the preprocessed THINGS-EEG2 recordings and the pretrained vision models. The guide there lists the data paths and all steps.
After extracting the features, train and evaluate one model with:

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

### 5. Tests

The tests need no data, weights or GPU:

```bash
python -m unittest discover -s encoding/tests
```

```bash
python -m unittest discover -s experiments/tests
```

```bash
python -m unittest discover -s rerun_v4/tests
```

### 6. Real-time Human Experiments

**Server**, on the GPU machine, after `prepare_assets.py`:

```bash
python server/improved_experiment.py --port 45525
```

**Client**, on the machine that shows the images:

```bash
pip install -r client/requirements.txt
```

```bash
python client/client.py --server_ip <server address> --port 45525
```

The experiment starts when the client connects. The participant types a rating from 0 to 1 and presses Enter.

- The client reads EEG from a Neuracle amplifier through its data service on `127.0.0.1:8712` and sends triggers through `COM3`. For other hardware, change `EEGModel` in [`client/pygame_utils.py`](client/pygame_utils.py).
- To try the experiment without EEG, add `--no_eeg` to **both** commands. Images are then optimized for the ratings.
- Set `MINDPILOT_OUTPUT_DIR` to a separate folder for each session. Use anonymous participant IDs such as `p01_s1`, never names.
- The server has no login. Run it only on a trusted network.

### Settings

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

---

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{li2026mindpilot,
  title={MindPilot: Closed-loop Visual Stimulation Optimization for Brain Modulation with {EEG}-guided Diffusion},
  author={Dongyang Li and Kunpeng Xie and Mingyang Wu and Yiwei Kong and Jiahua Tang and Haoyang Qin and Chen Wei and Quanying Liu},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=7jdmXx869Q}
}
```

MindPilot builds on the EEG encoder ATM-S from our earlier work:

```bibtex
@article{li2024visual,
  title={Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
  author={Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={102822--102864},
  year={2024}
}
```

## 😺 Acknowledgement

We sincerely thank the following works and their authors for providing valuable resources that supported this project:

- The [THINGS-EEG2](https://github.com/gifale95/eeg_encoding) dataset — *"[A large and rich EEG dataset for modeling human visual object recognition](https://doi.org/10.1016/j.neuroimage.2022.119754)"* by Alessandro T. Gifford, Kshitij Dwivedi, Gemma Roig, and Radoslaw M. Cichy.
- [FAST-DiReCT](https://github.com/kimyong95/guide-stable-diffusion/tree/fast-direct) — *"[Query-Efficient Online Black-box Guidance for Diffusion-Model Target Generation](https://openreview.net/forum?id=OmpTdjl7RV)"* by Kim Yong Tan, Yueming Lyu, Ivor Tsang, and Yew-Soon Ong.
- [D3PO](https://github.com/yk7333/D3PO) — *"[Using Human Feedback to Fine-tune Diffusion Models without Any Reward Model](https://arxiv.org/abs/2311.13231)"* by Kai Yang, Jian Tao, Jiafei Lyu, Chunjiang Ge, Jiaxin Chen, Qimai Li, Weihan Shen, Xiaolong Zhu, Xiu Li.
- [DDPO](https://github.com/kvablack/ddpo-pytorch) — *"[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)"* by Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine.
- [DPOK](https://github.com/google-research/google-research/tree/master/dpok) — *"[Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models](https://arxiv.org/abs/2305.16381)"* by Ying Fan, Olivia Watkins, Yuqing Du, Hao Liu, Moonkyung Ryu, Craig Boutilier, Pieter Abbeel, Mohammad Ghavamzadeh, Kangwook Lee, Kimin Lee.

📬 Contact [Dongyang Li](https://dongyangli-del.github.io/) if you have any questions or suggestions.

## 📜 License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
Files adapted from other projects keep their upstream licence headers.
Data and checkpoints on Hugging Face keep the licence stated on their card.
