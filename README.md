<div align="center">

# OpenOOD-VLM

### A Unified Benchmark and Research Codebase for Generalized OOD Detection with Vision-Language Models

[![Official Papers](https://img.shields.io/badge/Official%20Papers-6-8A2BE2?style=flat-square)](#paper-zoo)
[![Supported Methods](https://img.shields.io/badge/Supported%20Methods-8-1F6FEB?style=flat-square)](#supported-methods)
[![VLM OOD](https://img.shields.io/badge/Task-VLM%20OOD%20Detection-EA4AAA?style=flat-square)](#overview)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tvTpCM1_ju82Yygu40fy7Lc0L1YrlkQF?usp=sharing)

**OpenOOD-VLM** provides unified datasets, evaluation protocols, implementations, and reproducible scripts for  
**out-of-distribution detection**, **generalized OOD detection**, and **noisy test-time adaptation** with VLMs.

[Overview](#overview) ·
[Method Figures](#featured-method-figures) ·
[Paper Zoo](#paper-zoo) ·
[Installation](#installation) ·
[Datasets](#datasets) ·
[Quick Start](#quick-start) ·
[Contributors](#core-contributors) ·
[Citation](#citation)

</div>

---

## Overview

OpenOOD-VLM extends the [OpenOOD](https://github.com/Jingkang50/OpenOOD) ecosystem from vision-only models to **vision-language models**. It supports a broad spectrum of research settings:

- zero-shot and training-free OOD detection;
- prompt tuning and feature tuning;
- near-OOD and far-OOD evaluation;
- covariate-shifted in-distribution data;
- test-time adaptation under noisy OOD streams;
- natural-image, small-scale, large-scale, and medical benchmarks.

The codebase is intentionally modular. In most cases, a new method can be developed by modifying a **single Python implementation file**, while reusing the existing datasets, evaluators, metrics, and experiment scripts.

### Research Landscape

```mermaid
flowchart LR
    A["OpenOOD-VLM"] --> B["Training-based Adaptation"]
    A --> C["Training-free OOD Detection"]
    A --> D["Zero-shot Noisy TTA"]

    B --> B1["LAPT<br/>Automated Prompt Tuning"]
    B --> B2["KR-NFT<br/>Generalized Feature Tuning"]

    C --> C1["MCM / NegLabel<br/>Reproduced Baselines"]
    C --> C2["AdaNeg<br/>Adaptive Negative Proxies"]
    C --> C3["ANTS<br/>MLLM-shaped Negative Space"]
    C --> C4["TANL<br/>Activated Negative Labels"]

    D --> D1["DDE<br/>Dual Distribution Estimation"]
```

---

## Research Updates

| Year | Venue | Work | Highlight |
|:---:|:---:|---|---|
| 2026 | **ECCV** | [DDE](https://arxiv.org/abs/2606.25758) | Training-free dual distribution estimation for zero-shot noisy TTA |
| 2026 | **CVPR** | [TANL](https://arxiv.org/abs/2603.25250) | Test-time mining and scoring of activated negative labels |
| 2026 | **CVPR Oral** | [ANTS](https://arxiv.org/abs/2509.03951) | MLLM-guided adaptive negative textual space shaping |
| 2025 | **ACM MM** | [KR-NFT](https://arxiv.org/abs/2507.19847) | Knowledge-regularized negative feature tuning for generalized OOD |
| 2024 | **NeurIPS** | [AdaNeg](https://arxiv.org/abs/2410.20149) | Training-free adaptive negative proxies from test-time visual memory |
| 2024 | **ECCV** | [LAPT](https://arxiv.org/abs/2407.08966) | Label-driven automated prompt tuning for OOD detection |

---


## Featured Method Figures

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2606.25758">
        <img src="assets/paper_figures/dde_overview.png" width="100%" alt="DDE framework"/>
      </a>
      <br />
      <b>DDE · ECCV 2026</b>
      <br />
      <sub>Dual positive-feature and negative-label distribution estimation for zero-shot noisy TTA.</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2603.25250">
        <img src="assets/paper_figures/tanl_overview.png" width="100%" alt="TANL framework"/>
      </a>
      <br />
      <b>TANL · CVPR 2026</b>
      <br />
      <sub>Online activation estimation and activation-aware scoring for adaptive negative labels.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2509.03951">
        <img src="assets/paper_figures/ants_overview.png" width="100%" alt="ANTS framework"/>
      </a>
      <br />
      <b>ANTS · CVPR 2026 Oral</b>
      <br />
      <sub>MLLM-guided shaping of expressive and visually similar negative textual spaces.</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2507.19847">
        <img src="assets/paper_figures/krnft_overview.png" width="100%" alt="KR-NFT framework"/>
      </a>
      <br />
      <b>KR-NFT · ACM MM 2025</b>
      <br />
      <sub>Knowledge-regularized negative feature tuning for unseen-class and unseen-style generalization.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2410.20149">
        <img src="assets/paper_figures/adaneg_overview.png" width="100%" alt="AdaNeg framework"/>
      </a>
      <br />
      <b>AdaNeg · NeurIPS 2024</b>
      <br />
      <sub>Training-free adaptive negative proxies constructed from test-time visual memory.</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://arxiv.org/abs/2407.08966">
        <img src="assets/paper_figures/lapt_overview.png" width="100%" alt="LAPT framework"/>
      </a>
      <br />
      <b>LAPT · ECCV 2024</b>
      <br />
      <sub>Label-driven automated learning of distribution-aware prompts.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <sub>Figures are reproduced from the corresponding OpenOOD-VLM papers.</sub>
</p>

---

## Paper Zoo

### Official Methods

| Method | Venue | Setting | Core Idea | Reproduction |
|---|:---:|:---:|---|---|
| **DDE** | ECCV 2026 | Zero-shot noisy TTA | Models positive image-feature distributions and negative-label distributions for robust online ID classification and OOD filtering | `bash scripts/ood/dde/imagenet.sh` |
| **TANL** | CVPR 2026 | Zero-shot, training-free | Dynamically estimates label activation on the test stream and selects distribution-adaptive negative labels | `bash scripts/ood/TANL/official.sh` |
| **ANTS** | CVPR 2026 Oral | Zero-shot, training-free | Uses MLLM understanding and reasoning to construct expressive and visually similar negative textual spaces | `bash scripts/ood/ants/imagenet.sh` |
| **KR-NFT** | ACM MM 2025 | Few-shot feature tuning | Separates positive and negative feature spaces while regularizing pretrained knowledge for better unseen-class and unseen-style generalization | [Code](https://github.com/ZhuWenjie98/KRNFT) |
| **AdaNeg** | NeurIPS 2024 | Training-free test-time OOD | Builds task-adaptive and sample-adaptive negative proxies from a visual memory bank | `bash scripts/ood/adaneg/imagenet.sh` |
| **LAPT** | ECCV 2024 | Automated prompt tuning | Learns distribution-aware prompts using ID class names and automatically mined negative labels | `bash scripts/ood/lapt/test.sh` |

### Reproduced Baselines

| Method | Venue | Setting | Reproduction |
|---|:---:|:---:|---|
| [MCM](https://arxiv.org/abs/2211.13445) | NeurIPS 2022 | Zero-shot | `bash scripts/ood/mcm/official.sh` |
| [NegLabel](https://arxiv.org/abs/2403.20078) | ICLR 2024 | Zero-shot | `bash scripts/ood/neglabel/official.sh` |

---

## Core Contributors

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://github.com/YBZh">
        <img src="https://github.com/YBZh.png?size=160" width="110px;" alt="Yabin Zhang"/><br />
        <b>Yabin Zhang</b>
      </a>
      <br />
      Core contributor and maintainer
      <br />
      <sub>VLM-based OOD detection · negative-label learning · test-time adaptation</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://github.com/ZhuWenjie98">
        <img src="https://github.com/ZhuWenjie98.png?size=160" width="110px;" alt="Wenjie Zhu"/><br />
        <b>Wenjie Zhu</b>
      </a>
      <br />
      Core contributor and maintainer
      <br />
      <sub>Generalized OOD detection · MLLM reasoning · noisy test-time adaptation</sub>
    </td>
  </tr>
</table>

OpenOOD-VLM is jointly developed and maintained by **Yabin Zhang** and **Wenjie Zhu**, with contributions from collaborators across the associated research projects.

---

## Installation

### Option 1: Install from GitHub

```bash
pip install git+https://github.com/YBZH/OpenOOD-VLM.git
```

### Option 2: Editable Installation

```bash
git clone https://github.com/YBZH/OpenOOD-VLM.git
cd OpenOOD-VLM
pip install -e .
```

The implementation follows the environment and dataset conventions of [OpenOOD](https://github.com/Jingkang50/OpenOOD).

---

## Datasets

OpenOOD-VLM follows the OpenOOD data organization. Evaluation benchmarks can be downloaded automatically by the evaluator. For training experiments, use the [OpenOOD dataset download scripts](https://github.com/Jingkang50/OpenOOD/tree/main/scripts/download).

> ImageNet-1K training images must be downloaded from the official ImageNet website.

For the commonly used large-scale OOD benchmarks—**iNaturalist**, **SUN**, **Places**, and **Texture**—follow the instructions from the [large-scale OOD repository](https://github.com/deeplearning-wisc/large_scale_ood). These curated subsets remove classes that semantically overlap with ImageNet-1K.

### Default Directory Structure

```text
OpenOOD-VLM/
├── data/
│   ├── benchmark_imglist/
│   ├── images_classic/
│   └── images_largescale/
├── openood/
├── results/
│   ├── checkpoints/
│   └── ...
├── scripts/
├── main.py
└── ...
```

### Supported Benchmarks

<details>
<summary><b>Click to expand the complete dataset list</b></summary>

| ID Dataset | Near-OOD | Far-OOD | Covariate-shifted ID |
|---|---|---|---|
| **BIMCV** | CT-SCAN, X-Ray-Bone | MNIST, CIFAR-10, Texture, Tiny-ImageNet | — |
| **MNIST** | NotMNIST, FashionMNIST | Texture, CIFAR-10, TinyImageNet, Places365 | — |
| **CIFAR-10** | CIFAR-100, TinyImageNet | MNIST, SVHN, Texture, Places365 | — |
| **CIFAR-100** | CIFAR-10, TinyImageNet | MNIST, SVHN, Texture, Places365 | — |
| **ImageNet-200** | SSB-hard, NINCO | iNaturalist, Texture, OpenImage-O | ImageNet-C, ImageNet-R, ImageNet-v2 |
| **ImageNet-1K** | SSB-hard, NINCO | iNaturalist, Texture, OpenImage-O | ImageNet-C, ImageNet-R, ImageNet-v2 |
| **ImageNet-1K Traditional Four** | — | iNaturalist, SUN, Places, Texture | ImageNet-C, ImageNet-R, ImageNet-v2 |

</details>

---

## Quick Start

### Run an Official Method

```bash
# ECCV 2026: DDE
bash scripts/ood/dde/imagenet.sh

# CVPR 2026: TANL
bash scripts/ood/TANL/official.sh

# CVPR 2026 Oral: ANTS
bash scripts/ood/ants/imagenet.sh

# NeurIPS 2024: AdaNeg
bash scripts/ood/adaneg/imagenet.sh

# ECCV 2024: LAPT
bash scripts/ood/lapt/test.sh
```

### Combine AdaNeg with LAPT

```bash
bash scripts/ood/adaneg/plus_LAPT.sh
```

### Run Reproduced Baselines

```bash
# NeurIPS 2022: MCM
bash scripts/ood/mcm/official.sh

# ICLR 2024: NegLabel
bash scripts/ood/neglabel/official.sh
```

### LAPT Checkpoint

A pretrained LAPT checkpoint is available on [Google Drive](https://drive.google.com/file/d/1uHvqAraQDBuc_IjbqyLgSdjFDxesTAA7/view?usp=sharing).

---

## Developing a New Method

OpenOOD-VLM separates algorithm-specific logic from common infrastructure.

A typical workflow is:

1. select the closest existing method;
2. modify or add one algorithm implementation file;
3. reuse the existing data loaders, evaluator, metrics, and logging utilities;
4. add a lightweight shell script for reproducible experiments.

This design makes it easy to compare a new algorithm against all supported methods under a consistent evaluation protocol.

---

## Citation

Please cite the specific OpenOOD-VLM paper or papers that your work builds upon.

<details>
<summary><b>DDE · ECCV 2026</b></summary>

```bibtex
@inproceedings{zhu2026dde,
  title     = {Dual Distribution Estimation for Zero-shot Noisy Test-Time Adaptation with VLMs},
  author    = {Zhu, Wenjie and Zhang, Yabin and Xu, Liang and Jin, Xin and Zeng, Wenjun and Zhang, Lei},
  booktitle = {European Conference on Computer Vision},
  year      = {2026}
}
```

</details>

<details>
<summary><b>TANL · CVPR 2026</b></summary>

```bibtex
@inproceedings{zhang2026tanl,
  title     = {Activation Matters: Test-time Activated Negative Labels for OOD Detection with Vision-Language Models},
  author    = {Zhang, Yabin and Varma, Maya and Gao, Yunhe and Delbrouck, Jean-Benoit and Liu, Jiaming and Wang, Chong and Langlotz, Curtis},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```

</details>

<details>
<summary><b>ANTS · CVPR 2026 Oral</b></summary>

```bibtex
@inproceedings{zhu2026ants,
  title     = {ANTS: Adaptive Negative Textual Space Shaping for OOD Detection via Test-Time MLLM Understanding and Reasoning},
  author    = {Zhu, Wenjie and Zhang, Yabin and Jin, Xin and Zeng, Wenjun and Zhang, Lei},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```

</details>

<details>
<summary><b>KR-NFT · ACM MM 2025</b></summary>

```bibtex
@inproceedings{zhu2025knowledge,
  title     = {Knowledge Regularized Negative Feature Tuning of Vision-Language Models for Out-of-Distribution Detection},
  author    = {Zhu, Wenjie and Zhang, Yabin and Jin, Xin and Zeng, Wenjun and Zhang, Lei},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages     = {3565--3574},
  year      = {2025}
}
```

</details>

<details>
<summary><b>AdaNeg · NeurIPS 2024</b></summary>

```bibtex
@article{zhang2024adaneg,
  title   = {AdaNeg: Adaptive Negative Proxy Guided OOD Detection with Vision-Language Models},
  author  = {Zhang, Yabin and Zhang, Lei},
  journal = {Advances in Neural Information Processing Systems},
  volume  = {37},
  pages   = {38744--38768},
  year    = {2024}
}
```

</details>

<details>
<summary><b>LAPT · ECCV 2024</b></summary>

```bibtex
@inproceedings{zhang2024lapt,
  title     = {LAPT: Label-driven Automated Prompt Tuning for OOD Detection with Vision-Language Models},
  author    = {Zhang, Yabin and Zhu, Wenjie and He, Chenhang and Zhang, Lei},
  booktitle = {European Conference on Computer Vision},
  pages     = {271--288},
  year      = {2024},
  organization = {Springer}
}
```

</details>

---

## Acknowledgement

This repository is built upon [OpenOOD](https://github.com/Jingkang50/OpenOOD), an extensible benchmark and codebase for vision-based OOD detection.

We thank all collaborators, dataset creators, and open-source contributors whose work supports the OpenOOD-VLM research ecosystem.

---

<div align="center">

**OpenOOD-VLM — Reliable Vision-Language Models in the Open World**

</div>
