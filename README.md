<div align="center">

<h1><picture><source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg"><img src="assets/wordmark-light.svg" alt="MindPilot" width="430"></picture><br>
Closed-loop Visual Stimulation Optimization <br>for Brain Modulation with EEG-guided Diffusion</h1>

**Dongyang Li**<sup>1,\*</sup> · **Kunpeng Xie**<sup>1,\*</sup> · **Mingyang Wu**<sup>1</sup> · **Yiwei Kong**<sup>1,2</sup> · **Jiahua Tang**<sup>1,3</sup><br>
**Haoyang Qin**<sup>1</sup> · **Chen Wei**<sup>1,4,†</sup> · **Quanying Liu**<sup>1,4,5,†</sup>

<sup>1</sup>Southern University of Science and Technology · <sup>2</sup>University of Delaware · <sup>3</sup>PSL University<br>
<sup>4</sup>Omni-Intelligence · <sup>5</sup>Shenzhen Loop Area Institute<br>
<sup>\*</sup>Equal contribution · <sup>†</sup>Corresponding authors

[![ICLR 2026](https://img.shields.io/badge/ICLR-2026-e5322d?style=for-the-badge&labelColor=344054)](https://openreview.net/forum?id=7jdmXx869Q)
[![arXiv](https://img.shields.io/badge/arXiv-2602.10552-f4511e?style=for-the-badge&labelColor=344054&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2602.10552)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-ffb92e?style=for-the-badge&logo=huggingface&logoColor=101828)](https://huggingface.co/datasets/LidongYang/Mindpilot)

**Show an image. Read the EEG. Generate a better image.**<br>
**MindPilot steers image generation towards a target brain response, without gradients of the brain.**

[News](#-news) · [Highlights](#-highlights) · [Method](#-method) · [Release](#-release) · [Quick start](#-quick-start) · [Experiments](#-experiments) · [Docs](#-documentation) · [Citation](#-citation)

</div>

> [!IMPORTANT]
> **The corrected code is on the [`develop`](https://github.com/ncclab-sustech/MindPilot/tree/develop) branch. Please use it for new work.**
> It fixes the encoding pipeline, the pool retrieval and the benchmarks, and adds new simulations: see the [list of changes](https://github.com/ncclab-sustech/MindPilot/blob/develop/README.md#-changes-from-main).
> This branch keeps the first release.

## 📰 News

- **2027-01-02** · 🧠 Check out our follow-up work **[NeuroPlato](https://github.com/NeuroPlato/NeuroPlato)** (*A foundation model of visual brain activity across modalities and species*). One neural backbone, pretrained on 16 datasets with seven recording modalities in humans, macaques and mice, for visual decoding, neural encoding and signal conversion. [Paper](https://arxiv.org/abs/2612.24909) · [Project page](https://neuroplato.github.io) · [Weights](https://huggingface.co/NeuroPlato) · [Code](https://github.com/NeuroPlato/NeuroPlato)
- **2027-01-02** · 🔥 Check out our follow-up work **[BHA](https://github.com/ncclab-sustech/BHA)** (*Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding*, **ICLR 2027**). One brain encoder distils four vision teachers and decodes images from EEG, MEG, fMRI and MUA. [Paper](https://arxiv.org/abs/2611.36444) · [Project page](https://ncclab-sustech.github.io/BHA-project-page/) · [Demo](https://huggingface.co/spaces/LidongYang/BHA) · [Code](https://github.com/ncclab-sustech/BHA)
- **2026-12-29** · 🔧 The [`develop`](https://github.com/ncclab-sustech/MindPilot/tree/develop) branch is out, with the corrected code and new simulations.
- **2026-06-19** · 🧠 The [encoding](encoding/README.md) directory for training the proxy models is added.
- **2026-03-08** · 🚀 The code and the [Hugging Face](https://huggingface.co/datasets/LidongYang/Mindpilot) resources are updated.
- **2026-02-11** · 📄 The paper is on [arXiv](https://arxiv.org/abs/2602.10552), and the code is released.
- **2026-01-26** · 🎉 MindPilot is accepted to [**ICLR 2026**](https://openreview.net/forum?id=7jdmXx869Q).

## ✨ Highlights

- 🔁 **A closed loop between EEG and image generation.** Each round shows new images, compares the EEG they evoke with the target, and uses the result to choose and generate the next images.
- 🧭 **Guidance without gradients of the brain.** The brain is treated as a black box. A pseudo-model learns from the images shown so far in which direction the similarity to the target rises, and guides a frozen diffusion model that way.
- 🧠 **From simulation to human participants.** The same loop runs on image-to-EEG encoding models of 10 subjects and in real time with 10 participants, in an EEG-driven mental-matching task and a rating-driven emotion-regulation task.

<div align="center">
<img src="assets/examples.webp" alt="Target images and the images generated with their EEG features as target: 12 best, 12 median and 12 worst cases" width="100%">

<sub>Simulated EEG-guided generation (Subject 1): 12 best, median and worst of 200 targets by CLIP similarity.</sub>
</div>

## 🔬 Method

<div align="center">
<img src="assets/framework.webp" alt="MindPilot framework" width="100%">
</div>

1. **Respond.** An image batch evokes EEG, recorded from a participant or predicted by an encoding model.
2. **Compare.** An EEG encoder extracts the semantic feature ([ATM-S](https://github.com/dongyangli-del/EEG_Image_decode)) or the power spectrum. The similarity to the target is the reward.
3. **Guide.** The pseudo-model, a Gaussian process, predicts the reward from the image embedding. Its gradient moves the embedding, and [SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning) with [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) turns it into an image.
4. **Update.** A score table keeps every image tested so far and decides which ones the next round starts from.

## 🚀 Release

| Component | Where | Status |
|:--|:--|:--|
| Corrected code, benchmarks, guides and tests | [`develop`](https://github.com/ncclab-sustech/MindPilot/tree/develop) branch | ![Recommended](https://img.shields.io/badge/Recommended-e5322d?style=flat-square) |
| First release: generation, search, benchmarks | [`experiments/`](experiments) on this branch | ![Released](https://img.shields.io/badge/Released-1a7f37?style=flat-square) |
| First release: real-time server and client | [`server/`](server) · [`client/`](client) on this branch | ![Released](https://img.shields.io/badge/Released-1a7f37?style=flat-square) |
| Image-to-EEG encoding models | [`encoding/`](encoding/README.md) | ![Released](https://img.shields.io/badge/Released-1a7f37?style=flat-square) |
| Encoder and ATM-S weights | 🤗 [LidongYang/Mindpilot](https://huggingface.co/datasets/LidongYang/Mindpilot) | ![Released](https://img.shields.io/badge/Released-1a7f37?style=flat-square) |

## ⚡ Quick start

These steps use the `develop` branch. You need Linux, conda and an NVIDIA GPU with about 18 GB of memory.

```bash
git clone -b develop https://github.com/ncclab-sustech/MindPilot.git
cd MindPilot
bash setup.sh
conda activate MindPilot
```

Download the Subject 1 weights and the 200 test images, then run one closed loop:

```bash
python experiments/prepare_assets.py
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py --start 0 --end 1
```

The generated images and their scores are written to `outputs/iclr2026/<time>/`.

> [!TIP]
> The first run also fetches about 20 GB of public model weights. Set `HF_ENDPOINT` to use a mirror. For GeForce RTX 50 series cards, run `pip install torch==2.8.0 torchvision==0.23.0` after the setup.

## 🧪 Experiments

| Experiment | Question | Start here |
|:--|:--|:--|
| **Generation** | Can new images be steered towards a target EEG feature? | [Generation](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/generation.md#heuristic-generation) |
| **Interactive search** | Which images in a fixed pool evoke EEG close to the target? | [Search](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/generation.md#interactive-search) |
| **Benchmarks** | How does the loop compare with offline guidance, Bayesian optimization, CMA-ES and DDPO? | [Benchmarks](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/benchmarks.md) |
| **Encoding models** | How well do vision models predict the EEG of an image? | [Encoding](https://github.com/ncclab-sustech/MindPilot/blob/develop/encoding/README.md) |
| **Matched budgets** | What changes when every method sees the same number of images? | [Simulations](https://github.com/ncclab-sustech/MindPilot/blob/develop/rerun_v4/README.md) |
| **Human experiments** | Does the loop run in real time with a participant? | [Server and client](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/human_experiments.md) |

The results are in the [paper](https://arxiv.org/abs/2602.10552).

## 📚 Documentation

| Page | Content |
|:--|:--|
| [Weights and data](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/data.md) | Checkpoints, test images, linear encoder, external datasets |
| [Generation and search](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/generation.md) | Options of the main scripts and all settings |
| [Benchmarks](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/benchmarks.md) | Every benchmark script, run times and reproducibility |
| [Human experiments](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/human_experiments.md) | Server, client, EEG hardware and dry runs without EEG |
| [Changes](https://github.com/ncclab-sustech/MindPilot/blob/develop/docs/changes.md) | All differences from the first release |

<details>
<summary><b>Commands of the first release (this branch)</b></summary>

### Installation

#### Option 1: Quick Setup (Recommended)

```bash
cd MindPilot
chmod +x setup.sh
./setup.sh
conda activate MindPilot
```

#### Option 2: Manual Setup

```bash
conda env create -f environment.yml
conda activate MindPilot
```

### Weights and data

We provide pretrained model weights and preprocessed datasets on Hugging Face:

🤗 **[https://huggingface.co/datasets/LidongYang/Mindpilot](https://huggingface.co/datasets/LidongYang/Mindpilot)**

You can download using the Hugging Face CLI:

```bash
# Install huggingface_hub if not already installed
pip install huggingface_hub

# Download all files
huggingface-cli download LidongYang/Mindpilot --repo-type dataset --local-dir ./data
```

### 0. EEG Encoding Pipeline

The reproducible EEG encoding implementation lives in [`encoding/`](encoding/README.md).
It includes DNN feature extraction, PCA, linearizing encoding training, and
evaluation scripts. Large datasets, feature arrays, pretrained weights, and
generated results are intentionally excluded from Git and must be provided via
the documented environment variables.

### 1. Train EEG Readout Model

Train a neural network to predict EEG responses from visual features:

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

### 2. Interactive Search

Perform evolutionary search in the latent space for optimal stimuli:

```bash
jupyter notebook experiments/exp-interactive_search.ipynb
```

### 3. Heuristic Generation

Generate optimized visual stimuli using gradient-based optimization:

```bash
python experiments/exp-heuristic_generation_with_guidance_anyfeature.py
```

### 4. Benchmark Evaluation

#### Offline Generation Benchmark
```bash
bash experiments/run_benchmark_offline_generation.sh
```

#### Heuristic Generation Benchmark
```bash
bash experiments/run_benchmark_heuristic_generation.sh
```

#### Complete Benchmark Suite
```bash
bash experiments/run_benchmark_total.sh
```

### 5. Real-time Human Experiments

**Server side (runs optimization):**
```bash
python server/improved_experiment.py --port 5000
```

**Client side (presents stimuli and records EEG):**
```bash
python client/client.py --server_ip 192.168.1.100 --port 5000
```

</details>

## 📝 Citation

If MindPilot is useful for your work, please cite the MindPilot paper. If your work also uses or builds on one of our other papers, please cite that one as well:

| If you use or build on | Please cite |
|:--|:--|
| Closed-loop stimulation: images optimized with EEG feedback, or the code or results of this repository | **MindPilot** · ICLR 2026 · [paper](https://arxiv.org/abs/2602.10552) |
| The EEG encoder ATM-S, on which MindPilot builds, or its two-stage EEG-to-image pipeline | **ATM** · NeurIPS 2024 · [paper](https://arxiv.org/abs/2403.07721) · [code](https://github.com/dongyangli-del/EEG_Image_decode) |
| Multimodal alignment: one embedding space for EEG, MEG and fMRI | **BrainFLORA** · ACM MM 2025 · [paper](https://arxiv.org/abs/2507.09747) · [code](https://github.com/ncclab-sustech/BrainFLORA) |
| Several vision models as teachers of one brain encoder | **BHA** · ICLR 2027 · [paper](https://arxiv.org/abs/2611.36444) · [code](https://github.com/ncclab-sustech/BHA) |
| A pretrained foundation model across recording modalities and species, for decoding, neural encoding or signal conversion | **NeuroPlato** · arXiv 2026 · [paper](https://arxiv.org/abs/2612.24909) · [code](https://github.com/NeuroPlato/NeuroPlato) |

**MindPilot**

```bibtex
@inproceedings{li2026mindpilot,
  title={MindPilot: Closed-loop Visual Stimulation Optimization for Brain Modulation with {EEG}-guided Diffusion},
  author={Dongyang Li and Kunpeng Xie and Mingyang Wu and Yiwei Kong and Jiahua Tang and Haoyang Qin and Chen Wei and Quanying Liu},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=7jdmXx869Q}
}
```

**ATM, BrainFLORA, BHA and NeuroPlato**

```bibtex
@article{li2024visual,
  title={Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
  author={Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={102822--102864},
  year={2024}
}

@inproceedings{li2025brainflora,
  title={BrainFLORA: Uncovering Brain Concept Representation via Multimodal Neural Embeddings},
  author={Li, Dongyang and Qin, Haoyang and Wu, Mingyang and Wei, Chen and Liu, Quanying},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={5577--5586},
  year={2025},
  doi={10.1145/3746027.3754996}
}

@inproceedings{li2027bha,
  title={Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding},
  author={Li, Dongyang and Jiang, Peng and Zuo, Jiayu and Wei, Chen and Wang, Mei and Wang, Liyuan and Jia, Xiaoxuan and Liu, Quanying},
  booktitle={International Conference on Learning Representations},
  year={2027},
  url={https://arxiv.org/abs/2611.36444}
}

@article{neuroplato,
  title={A foundation model of visual brain activity across modalities and species},
  author={Li, Dongyang and Ye, Fan and Zhangren, Zimo and Zhou, Ying and Wang, Liyuan and Jia, Xiaoxuan},
  journal={arXiv preprint arXiv:2612.24909},
  year={2026},
  url={https://arxiv.org/abs/2612.24909}
}
```

## 🙏 Acknowledgements

- **Data:** [THINGS-EEG2](https://github.com/gifale95/eeg_encoding) ([paper](https://doi.org/10.1016/j.neuroimage.2022.119754)), [ArtPhoto](https://www.imageemotion.org), [GAPED](https://www.unige.ch/cisa/research/materials-and-online-research/research-material/) and [EmoSet](https://vcc.tech/EmoSet).
- **Black-box guidance:** [FAST-DiReCT](https://github.com/kimyong95/guide-stable-diffusion/tree/fast-direct) ([paper](https://openreview.net/forum?id=OmpTdjl7RV)).
- **Reinforcement learning for diffusion models:** [DDPO](https://github.com/kvablack/ddpo-pytorch) ([paper](https://arxiv.org/abs/2305.13301)), [DPOK](https://github.com/google-research/google-research/tree/master/dpok) ([paper](https://arxiv.org/abs/2305.16381)) and [D3PO](https://github.com/yk7333/D3PO) ([paper](https://arxiv.org/abs/2311.13231)).

Questions and suggestions are welcome: open an [issue](https://github.com/ncclab-sustech/MindPilot/issues) or contact [Dongyang Li](https://dongyangli-del.github.io/).

## ⚖️ License

The code is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Files adapted from other projects keep their upstream licence headers. Data and checkpoints on Hugging Face keep the licence stated on their card.

<div align="center">

[![Python 3.10](https://img.shields.io/badge/Python-3.10-475569?style=flat-square&labelColor=64748b)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-475569?style=flat-square&labelColor=64748b)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MITNC--1.0-475569?style=flat-square&labelColor=64748b)](LICENSE)

</div>
