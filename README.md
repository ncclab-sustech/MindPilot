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

> [!IMPORTANT]
> **The corrected code is on the [`develop`](https://github.com/ncclab-sustech/MindPilot/tree/develop) branch. Please use it for new work.**
> It fixes the encoding pipeline, the pool retrieval and the benchmarks, and adds new simulations: see the [list of changes](https://github.com/ncclab-sustech/MindPilot/blob/develop/README.md#-changes-from-main).
> This branch keeps the first release.
>
> ```bash
> git clone -b develop https://github.com/ncclab-sustech/MindPilot.git
> ```

## 📰 News

- 🔧 **2026.12.29**: We add the [`develop`](https://github.com/ncclab-sustech/MindPilot/tree/develop) branch with the corrected code.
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


---

## 📦 Pretrained Weights & Datasets

We provide pretrained model weights and preprocessed datasets on Hugging Face:

🤗 **[https://huggingface.co/datasets/LidongYang/Mindpilot](https://huggingface.co/datasets/LidongYang/Mindpilot)**

You can download using the Hugging Face CLI:

```bash
# Install huggingface_hub if not already installed
pip install huggingface_hub

# Download all files
huggingface-cli download LidongYang/Mindpilot --repo-type dataset --local-dir ./data
```

### External Datasets

Download the additional datasets from the following sources:

| Dataset | Description | Download Link |
|:-------:|:------------|:--------------|
| **THINGS-EEG2** | Natural images with EEG responses | [OSF](https://osf.io/3jk45/) |
| **ArtPhoto** | Artistic photographs with emotion ratings | [ImageEmotion](https://www.imageemotion.org) |
| **GAPED** | Geneva Affective Picture Database | [UNIGE](https://www.unige.ch/cisa/research/materials-and-online-research/research-material/) |
| **EmoSet** | Large-scale emotion dataset | [VCC Tech](https://vcc.tech/EmoSet) |


---

## 🎓 Usage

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


## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@article{li2024visual,
  title={Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion},
  author={Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={102822--102864},
  year={2024}
}
@inproceedings{2026mindpilot,
  title={MindPilot: Closed-loop Visual Stimulation Optimization for Brain Modulation with {EEG}-guided Diffusion},
  author={Dongyang Li, Kunpeng Xie, Mingyang Wu, Yiwei Kong, Jiahua Tang, Haoyang Qin, Chen Wei, Quanying Liu },
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=7jdmXx869Q}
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
