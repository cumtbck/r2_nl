# RD2NL: Robust Dataset Distillation for Chest X-ray Image Classification Under Noisy Labels

This repository contains the implementation of my research project on **robust dataset distillation for Chest X-ray Image Classification Under Noisy Labels**. The goal is to construct a compact yet informative synthetic dataset from noisy medical images while improving robustness, efficiency, and cross-architecture generalization.

The codebase provides a complete experimental pipeline, including noisy-label simulation, robust feature learning, label correction, distribution matching, synthetic data optimization, and downstream evaluation. It is designed to be **modular, reproducible, and extensible** for future research on data-centric medical AI.

---

## Highlights

- Medical image dataset distillation pipeline with complete data preprocessing, condensation, training, and evaluation.
- Robust learning design for noisy medical labels with multiple noise types (symmetric, pairflip).
- Label Refurbish Unit (LRU) using an error-bounded mechanism (AdaCorr) based on likelihood ratios for robust feature space purification.
- Multiple distribution matching strategies: M3D (Multi-Moment Matching), NCFM (Noise Correction Framework), Wasserstein, KLD, etc.
- Multi-teacher ensemble pretraining for robust supervision signal.
- Cross-architecture evaluation (ConvNet, ResNet18, etc.) to verify synthetic data generalization.
- Config-driven experiments via YAML files for easy reproduction.
- Multi-GPU Distributed Data Parallel (DDP) support.
- Comprehensive efficiency tracking (time, GPU memory).

---

## Method Overview

Our framework consists of three stages:

![Overall Framework](pics/Pipeline.png)

```
Noisy Medical Images  -->  Stage 1: Label Pre-denoising (Robust feature extractor & repair labels)
                                          |
                                          v
                          Stage 2: Image Condensing (Synthesize compact data via NCFM)
                                          |
                                          v
                          Stage 3: Downstream Evaluation (Train student on synthetic data -> Test)
```

1. **Pretrain**: Train a Label Denoising Net (LDN) on the full noisy dataset. The LDN learns a robust feature extractor and simultaneously repairs suspicious labels using an error-bounded likelihood ratio mechanism, establishing a purified feature space.

2. **Condense**: Initialize a small synthetic dataset from real samples, then optimize it via an adversarial min-max distribution matching mechanism. In the robust feature space, the synthetic data is aligned to the real data by matching neural characteristic functions in the complex plane. A Sample Net generates adversarial frequencies for this matching.

3. **Evaluate**: Train a fresh student model on the synthetic dataset and evaluate on the original test set. Supports multiple training modes (standard, Self-KD, Teacher-KD, hybrid soft+hard labels) and cross-architecture evaluation.

---

## Repository Structure

```text
.
├── argsprocessor/            # Config system: YAML parsing and CLI argument merging
├── condense/                 # Core condensation pipeline
│   ├── condense_script.py        # Main condensation entry point (NCFM+M3D)
│   └── condense_dm_lrt.py        # Alternative: DM + LRT condensation path
├── condenser/                # Condenser module components
│   ├── Condenser.py              # Core Condenser class orchestrating condensation
│   ├── compute_loss.py           # Loss functions (M3D, NCFM, Wasserstein, KLD, MSE, etc.)
│   ├── subsample.py              # Subsampling strategies (K-Center, Herding, Random)
│   ├── decode.py                 # Synthetic data decoding/unnormalization
│   ├── evaluate.py               # Mid-condensation evaluation
│   └── condense_transfom.py      # Transformation logic (SampleNet generator)
├── config/                   # YAML experiment configuration files
│   ├── ipc1/covid.yaml           # IPC=1 COVID-19 config
│   ├── ipc5/covid.yaml           # IPC=5 COVID-19 config
│   ├── ipc10/covid.yaml          # IPC=10 COVID-19 config
│   └── ipc10/pathmnist.yaml      # IPC=10 PathMNIST config
├── data/                     # Dataset preparation and noise injection
│   ├── covid.py                  # COVID-19 X-ray dataset (4 classes)
│   ├── pathmnist.py              # PathMNIST dataset (9 classes)
│   ├── noise.py                  # Label noise injection (symmetric/asymmetric/pairflip)
│   ├── dataloader.py             # Class-balanced dataloaders
│   ├── transform.py              # Image transforms
│   └── dataset_statistics.py     # Precomputed mean/std
├── evaluation/               # Downstream evaluation
│   └── evaluation_script.py      # Train student on synthetic data, test on real data
├── LR/                       # Label Refurbishment (LRT)
│   └── ClassLRTcorrect.py        # EMA-based pseudo-label correction
├── models/                   # Model architectures
│   ├── convnet.py                # Configurable ConvNet backbone
│   ├── network.py                # Comprehensive model zoo
│   ├── resnet.py, resnet_ap.py   # ResNet variants
│   ├── densenet.py               # DenseNet
│   └── eval_networks.py          # Model factory for evaluation
├── network/                  # Specialized network architectures
│   ├── net.py                    # Simple CNN for 224x224 grayscale
│   └── robust_net.py             # Noise-robust network (multi-head, weight network)
├── NCFM/                     # Noise Correction Framework Module
│   ├── NCFM.py                   # NCFM loss combining CF + in-distribution matching
│   ├── m3d_loss.py               # M3D (Multi-Moment Distribution Matching) loss
│   └── SampleNet.py              # Small generator for synthetic data
├── pretrain/                 # Teacher model pretraining
│   └── pretrain_script.py        # Ensemble teacher pretraining entry point
├── tools/                    # Utility tools
│   └── export_synset_samples.py  # Visualize synthetic dataset samples
├── utils/                    # Shared utilities
│   ├── utils.py                  # Central utility (model/dataloader/loss factory)
│   ├── train_val.py              # Training and validation loops
│   ├── init_script.py            # DDP setup, seeding, directory creation
│   ├── ddp.py                    # DDP metric synchronization
│   ├── diffaug.py                # Differentiable augmentation
│   ├── experiment_tracker.py     # Logging, checkpointing, efficiency tracking
│   ├── scheduler_factory.py      # LR scheduler factory
│   ├── mix_cut_up.py             # CutMix utilities
│   └── plot_utils.py             # Confusion matrix, training curves
├── docs/                     # Paper and documentation
│   └── RD2NL-caokai.pdf          # Project paper
├── pics/                     # Visualization assets
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <repo-url>
cd d2_nl

conda create -n d2nl python=3.10
conda activate d2nl

pip install -r requirements.txt
```

### Requirements

| Package | Version |
|---------|---------|
| Python | 3.10 |
| PyTorch | 2.5.0 |
| torchvision | 0.20.0 |
| numpy | 2.2.1 |
| matplotlib | 3.8.4 |
| PyYAML | 6.0.2 |
| tqdm | 4.66.4 |
| termcolor | 3.1.0 |
| POT | >=0.9.0 |
| geoopt | >=0.5.0 |

---

## Dataset Preparation

This project supports two medical image datasets:

### COVID-19 Chest X-ray

4-class classification: `Normal`, `Lung_Opacity`, `Ground_Glass`, `Severe`.

The dataset will be automatically downloaded via `kagglehub` on first run. Alternatively, organize it manually:

```text
data/
└── covid/
    ├── Normal/
    ├── Lung_Opacity/
    ├── Ground_Glass/
    └── Severe/
```

### PathMNIST

9-class colorectal cancer histology classification. Downloaded automatically via the `medmnist` package.

Due to data license restrictions, this repository does not redistribute the original medical images.

---

## Quick Start

The complete pipeline is run in three stages. All scripts are config-driven via YAML files.

### Stage 1: Pretrain Teacher Models

Train an ensemble of teacher models on the full (potentially noisy) dataset:

```bash
torchrun --nproc_per_node=4 pretrain/pretrain_script.py \
    --config_path config/ipc10/covid.yaml \
    --gpu 0,1,2,3 \
    --run_mode Pretrain
```

The pretrained models are saved to the directory specified by `save_path.pretrain_dir` in the config.

### Stage 2: Condense Synthetic Dataset

Synthesize a compact dataset (e.g., IPC=10 means 10 images per class):

```bash
torchrun --nproc_per_node=4 condense/condense_script.py \
    --config_path config/ipc10/covid.yaml \
    --gpu 0,1,2,3 -i 10 \
    --run_mode Condense
```

With label noise and Label Refurbish Unit (LRU):

```bash
torchrun --nproc_per_node=4 condense/condense_script.py \
    --config_path config/ipc10/covid.yaml \
    --gpu 0,1,2,3 -i 10 \
    --run_mode Condense \
    --noise_type asymmetric --noise_level 0.4 --LR
```

The synthetic dataset is saved as `synth_data_final.pt` in the output directory.

### Stage 3: Evaluate on Synthetic Data

Train a student model on the synthetic dataset and test on the full test set:

```bash
torchrun --nproc_per_node=2 evaluation/evaluation_script.py \
    --config_path config/ipc10/covid.yaml \
    --gpu 0,1 -i 10 \
    --run_mode Evaluation \
    --load_path <path_to_synth_data_final.pt>
```

### Visualize Synthetic Samples

Generate a composite image of synthetic samples per class:

```bash
python tools/export_synset_samples.py \
    --synset_path <path_to_synth_data_final.pt> \
    --dataset covid --unnormalize
```

---

## Configuration

All experiment parameters are controlled through YAML config files. Example structure:

```yaml
dataset:
  dataset: covid          # Dataset name
  nclass: 4               # Number of classes
  size: 112               # Input image size
  batch_real: 1024        # Batch size for real data during condensation

network:
  net_type: convnet       # Teacher/student architecture
  depth: 3                # Network depth
  width: 1.0              # Network width multiplier
  norm_type: instance     # Normalization type

train:
  model_num: 20           # Number of teacher models
  pertrain_epochs: 120    # Pretraining epochs
  seed: 0                 # Random seed

condense:
  ipc: 10                 # Images per class
  num_premodel: 20        # Number of pretrained models to use
  niter: 12000            # Condensation iterations
  dis_metrics: ["NCFM"]   # Distribution matching metrics

augmentation:
  mixup: cut              # CutMix augmentation
  dsa: True               # Differentiable augmentation
```

Configuration details:
- `dis_metrics`: Choose from `["NCFM"]`, `["M3D"]`, `["Wasserstein"]`, `["ACD"]`, `["KLD"]`, or combine multiple: `["NCFM", "M3D"]`
- `noise_type`: `symmetric` (uniform), `asymmetric` (class-confusion based), `pairflip`, or `none` (clean)
- `noise_level`: Noise ratio in [0, 1]
- `--LR`: Enable Label Refurbish Unit (LRU) for robust label correction

---

## Label Noise Handling

The framework supports robust learning with noisy labels through:

### Noise Injection (`data/noise.py`)

| Noise Type | Description |
|------------|-------------|
| `symmetric` | Uniform random label flipping with probability `noise_level` |
| `asymmetric` | Class-dependent confusion (e.g., COVID <-> Viral Pneumonia, Normal <-> Lung Opacity) |
| `pairflip` | Flips labels between adjacent class pairs |
| CSV-based | Load external noisy labels from a CSV file |

### Label Refurbish Unit - LRU (`LR/ClassLRTcorrect.py`)

LRU corrects noisy labels during training by computing the likelihood ratio between the original label and the maximum posterior class. If this ratio falls below a predefined threshold, the label is flipped according to the error-bounded principle (AdaCorr), preserving hard cases while purifying the feature space.

### Noise Correction Framework - NCFM (`NCFM/NCFM.py`)

NCFM maintains running statistics of teacher model outputs per class and combines distribution matching with noise correction during condensation.

### Robust Network (`network/robust_net.py`)

A specialized architecture with multi-head classifiers and a learned weight network, designed for high noise rates (tested up to 80% noise).

---

## Loss Functions

The condensation stage supports multiple distribution matching objectives:

| Loss | Description |
|------|-------------|
| **M3D** | Multi-Moment Distribution Matching: aligns class-wise means, margins, and joint means between real and synthetic feature distributions |
| **NCFM** | Noise Correction Framework: combines cross-correlation frequency alignment with in-distribution matching |
| **Wasserstein** | Optimal transport-based distribution matching |
| **ACD** | Angular/Cosine Distance matching |
| **KLD** | KL Divergence matching |
| **MSE** | Mean Squared Error matching |

Multi-loss combinations are supported (e.g., `dis_metrics: ["NCFM", "M3D"]`) with configurable per-loss weights.

---

## Results

![Noise Robustness](pics/Noisy_Plot.png)

*Figure: Noise robustness curves under Uniform and Pair-flip noise.*

We compare our method's synthetic sample quality against existing baselines:

**Hop-TM Synthetic Samples (Uniform 40% IPC=1):**
![Hop-TM Synthetic Samples](pics/uniform0.4_IPC1_display_hoptm.png)

**RD2NL (Ours) Synthetic Samples (Uniform 40% IPC=1):**
![RD2NL Synthetic Samples](pics/uniform0.4_IPC1_display_ours.png)

Output from each stage is saved in a structured directory:

```text
results/
└── condense/
    └── D2NL/
        └── covid/
            └── clean/
                └── ipc10/
                    ├── synth_data_final.pt    # Final synthetic dataset
                    ├── images/                 # Visualized synthetic samples
                    ├── logs/                   # Training logs
                    ├── checkpoints/            # Model checkpoints
                    └── stats_*.json            # Efficiency statistics
```

Evaluation results include accuracy, precision, recall, F1-score, confusion matrix, and support cross-architecture evaluation (ConvNet, ResNet18, etc.).

---

## Reproducibility

All experiments use fixed random seeds (configurable via `train.seed` in YAML). The full pipeline can be reproduced with:

```bash
# 1. Pretrain teachers
torchrun --nproc_per_node=4 pretrain/pretrain_script.py \
    --config_path config/ipc10/covid.yaml --gpu 0,1,2,3

# 2. Condense
torchrun --nproc_per_node=4 condense/condense_script.py \
    --config_path config/ipc10/covid.yaml --gpu 0,1,2,3 -i 10

# 3. Evaluate
torchrun --nproc_per_node=2 evaluation/evaluation_script.py \
    --config_path config/ipc10/covid.yaml --gpu 0,1 -i 10 \
    --load_path results/condense/D2NL/covid/clean/ipc10/synth_data_final.pt
```

Experiment logs and results will be saved to the output directory configured in the YAML file.

---

## Contact

Kai Cao
Email: kaicao1848@gmail.com

---

## Acknowledgements

This implementation is partly inspired by or borrows code from the following repositories:
- [NCFM](https://github.com/gszfwsb/NCFM)
- [LRT](https://github.com/pingqingsheng/LRT)