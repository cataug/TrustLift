# TrustLift

### Harm-Aware Selective Verification under Counterfactual Image Replacement

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Execution-CPU--friendly-2A9D8F" alt="CPU friendly">
  <img src="https://img.shields.io/badge/Task-Multimodal%20Misinformation-E76F51" alt="Multimodal misinformation">
  <img src="https://img.shields.io/badge/Focus-Harm--Aware%20Triage-6D597A" alt="Harm-aware triage">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-F4A261" alt="Research prototype">
</p>

<p align="center">
  <b>TrustLift identifies multimodal false-reassurance errors that ordinary confidence-based abstention fails to detect.</b>
</p>

<p align="center">
  <img src="figures_v2/05_key_summary.png" width="92%" alt="TrustLift key results">
</p>

---

## Overview

Multimodal misinformation is not always produced by a visibly manipulated image. A genuine or topically plausible image can be paired with a misleading caption, removed from its original context, or used to make an unsupported claim appear trustworthy.

**TrustLift** studies this failure mode as **false reassurance**:

> a harmful error in which a misleading multimodal claim is accepted as truthful or supported.

Instead of replacing the underlying verifier, TrustLift adds a lightweight harm-aware triage layer. The framework combines:

- text and image verification probabilities;
- visual persuasion lift;
- image–text similarity;
- prediction entropy and margin;
- random and semantically hard image replacements;
- counterfactual probability shifts;
- out-of-fold harm-aware gate training;
- selective abstention for human review.

The complete pipeline uses frozen representations and lightweight classifiers. All reported V2 experiments can be executed on CPU after feature extraction.

---

## Main idea

Given text \(t\), image \(i\), and optional evidence \(e\), TrustLift compares a text-based prediction with a multimodal prediction.

The visual persuasion lift for class \(y\) is

\[
L_y =
p(y \mid t,i,e)
-
p(y \mid t,e).
\]

A positive lift toward a trustworthy verdict is potentially harmful when the underlying pair is misleading.

TrustLift also evaluates counterfactual images:

- **Random swap** — an image sampled from another training example;
- **Hard swap** — a semantically related but incorrect image;
- **Original image** — the observed image–text pair.

These views are converted into compact risk features and passed to a harm-aware gate:

\[
r =
g(
p_{\text{text}},
p_{\text{multi}},
L,
H,
S_{\text{image-text}},
\Delta_{\text{random}},
\Delta_{\text{hard}}
).
\]

The base prediction is retained at low risk. High-risk cases are abstained and referred for human verification.

---

## Key results

### VERITE 3-way false-reassurance detection

The main 3-way task distinguishes truthful, miscaptioned, and out-of-context examples.

| Risk estimator | Harmful AUROC ↑ | Harmful AUPRC ↑ | FRR at 90% coverage ↓ | Harmful capture at 90% ↑ |
|---|---:|---:|---:|---:|
| Confidence | 0.628 | 0.177 | 0.181 | 0.107 |
| Margin | 0.626 | 0.212 | 0.173 | 0.143 |
| Swap sensitivity | 0.694 | 0.207 | 0.169 | 0.192 |
| **TrustLift Logistic Gate** | **0.930** | **0.560** | **0.134** | **0.313** |

Compared with confidence-based abstention, TrustLift provides:

- **+0.302 harmful AUROC**;
- more than **3× harmful AUPRC**;
- approximately **26% relative reduction** in false reassurance at 90% coverage;
- nearly **3× harmful-error capture** at comparable coverage.

### VERITE binary verification

| Risk estimator | Harmful AUROC ↑ | Harmful AUPRC ↑ | FRR at 90% coverage ↓ |
|---|---:|---:|---:|
| Confidence | 0.842 | 0.521 | 0.194 |
| Swap sensitivity | 0.828 | 0.377 | **0.180** |
| TrustLift Logistic Gate | 0.910 | 0.585 | 0.184 |
| **TrustLift HGB Gate** | **0.922** | **0.624** | 0.182 |

The improvement is smaller on the binary task because confidence is already a strong risk signal, but the harm-aware gates still improve both AUROC and AUPRC.

<p align="center">
  <img src="figures_v2/02_risk_vs_gate.png" width="94%" alt="Risk baselines and TrustLift gates">
</p>

---

## Counterfactual augmentation

TrustLift evaluates four training configurations:

| Configuration | Added training pairs |
|---|---|
| `none` | Original examples only |
| `random` | Random image replacements |
| `hard` | Semantically hard image replacements |
| `random_hard` | Both random and hard replacements |

Counterfactual augmentation mainly improves robustness rather than standard in-distribution classification.

For VERITE 3-way:

| Configuration | Macro-F1 ↑ | Hard-swap detection ↑ | Random-swap detection ↑ |
|---|---:|---:|---:|
| None | 0.628 | 0.402 | 0.730 |
| Random | **0.632** | 0.599 | 0.904 |
| Hard | 0.621 | 0.737 | 0.926 |
| Random + Hard | 0.624 | **0.752** | **0.955** |

Random augmentation preserves standard performance, while combined augmentation gives the strongest resistance to image replacement.

<p align="center">
  <img src="figures_v2/01_cf_augmentation.png" width="94%" alt="Counterfactual augmentation">
</p>

---

## Feature ablations

The V2 gate uses probabilities, uncertainty, similarity, persuasion-lift, and counterfactual features.

On VERITE 3-way:

| Gate configuration | Harmful AUPRC ↑ |
|---|---:|
| **Full TrustLift** | **0.560** |
| No lift | 0.520 |
| No counterfactual features | 0.485 |
| No similarity features | 0.476 |
| Probabilities only | 0.473 |

The strongest degradation occurs when counterfactual and cross-modal similarity features are removed.

<p align="center">
  <img src="figures_v2/03_gate_ablations.png" width="90%" alt="TrustLift feature ablations">
</p>

---

## Datasets

### VERITE

VERITE contains truthful, miscaptioned, and out-of-context image–caption pairs.

TrustLift uses:

- released CLIP ViT-L/14 image embeddings;
- released CLIP ViT-L/14 text embeddings;
- 3-way and binary verification tasks;
- leakage-controlled connected-component folds;
- random and hard counterfactual image swaps.

Repository:

- https://github.com/stevejpapad/image-text-verification

### AVerImaTeC

AVerImaTeC provides real-world multimodal fact-checking claims, images, evidence questions, answers, and justifications.

TrustLift uses it for:

- Refuted-vs-Other verification;
- evidence-aware ablation;
- false-reassurance auditing;
- external evaluation of selective risk;
- qualitative case analysis.

Dataset:

- https://huggingface.co/datasets/Rui4416/AVerImaTeC

### Data distribution

Raw datasets and third-party repositories are **not redistributed** in this repository.

The included manifests preserve the evaluated structure without including the raw media:

```text
manifests/
├── averimatec_manifest.csv
├── verite_manifest.csv
└── dataset_summary.json
```

---

## Leakage-controlled evaluation

VERITE contains related image–caption combinations, so ordinary random splitting can leak duplicated or connected content across train and test partitions.

The corrected TrustLift protocol:

1. constructs connected components from shared captions and images;
2. keeps every connected component within one fold;
3. checks exact caption overlap;
4. checks exact image overlap;
5. checks group overlap;
6. trains the gate using inner out-of-fold predictions only;
7. selects counterfactual configurations using training data only;
8. leaves each outer test fold untouched.

The saved sanity reports confirm zero overlap across evaluated folds.

---

## Repository structure

```text
TrustLift/
├── environment/
│   └── runtime_versions.txt
│
├── figures_v2/
│   ├── 01_cf_augmentation.png
│   ├── 02_risk_vs_gate.png
│   ├── 03_gate_ablations.png
│   ├── 04_averimatec_audit.png
│   └── 05_key_summary.png
│
├── manifests/
│   ├── averimatec_manifest.csv
│   ├── verite_manifest.csv
│   └── dataset_summary.json
│
├── models/
│   └── model metadata
│
├── outputs/
│   └── initial experiment results
│
├── outputs_corrected/
│   ├── leakage-controlled results
│   ├── fold audits
│   └── corrected summaries
│
├── outputs_v2/
│   ├── counterfactual augmentation results
│   ├── risk baseline results
│   ├── gate model results
│   ├── feature ablations
│   ├── AVerImaTeC audit
│   ├── logs
│   └── sanity reports
│
├── qualitative_v2/
│   ├── qualitative figures
│   └── case-level score tables
│
├── src/
│   ├── build_manifests.py
│   ├── trustlift_pipeline.py
│   ├── trustlift_pipeline_corrected.py
│   ├── trustlift_v2.py
│   ├── make_v2_figures.py
│   ├── make_v2_qualitative.py
│   └── make_verite_qualitative_from_downloaded.py
│
├── check_v2_results.py
├── run_cpu.sh
├── run_corrected_cpu.sh
└── run_v2_cpu.sh
```

---

## Requirements

Core dependencies:

```text
numpy
pandas
scikit-learn
matplotlib
Pillow
torch
transformers
```

The exact software versions used for the reported experiments are stored in:

```text
environment/runtime_versions.txt
```

PyTorch and Transformers are required for initial CLIP feature extraction. The V2 experiments reuse cached embeddings and rely primarily on NumPy, pandas, and scikit-learn.

---

## Expected local data layout

```text
TrustLift/
├── data/
│   └── AVerImaTeC/
│       ├── raw/
│       │   ├── train.json
│       │   └── val.json
│       └── extracted/
│           ├── images/
│           └── test_data/
│
└── external/
    └── image-text-verification/
        └── VERITE/
            ├── VERITE.csv
            ├── VERITE_articles.csv
            ├── VERITE_clip_image_embeddings_ViTL14.npy
            └── VERITE_clip_text_embeddings_ViTL14.npy
```

Model weights, raw images, downloaded datasets, local environments, and feature caches are excluded from Git.

---

## Quick start

### 1. Clone

```bash
git clone git@github.com:cataug/TrustLift.git
cd TrustLift
```

### 2. Configure portable paths

The launchers accept environment-variable overrides:

```bash
export TRUSTLIFT_ROOT="$PWD"
export TRUSTLIFT_PYTHON="$(command -v python)"
export TRUSTLIFT_CPU_THREADS=4
```

The scripts explicitly disable CUDA for the reported CPU experiments.

### 3. Build or validate manifests

```bash
"$TRUSTLIFT_PYTHON" src/build_manifests.py
```

### 4. Run corrected preflight

```bash
bash run_corrected_cpu.sh preflight
```

### 5. Run the corrected base evaluation

```bash
bash run_corrected_cpu.sh
```

Corrected outputs are written to:

```text
outputs_corrected/
```

---

## TrustLift V2

### Preflight

```bash
bash run_v2_cpu.sh preflight
```

### Inspect the experiment plan

```bash
bash run_v2_cpu.sh plan
```

### Run all V2 experiments

```bash
bash run_v2_cpu.sh
```

The V2 launcher:

- disables CUDA;
- limits CPU thread counts;
- disables online Hugging Face access;
- writes live output to the terminal;
- saves timestamped logs;
- leaves the terminal open after completion.

V2 outputs are written to:

```text
outputs_v2/
```

---

## Inspect results

```bash
"$TRUSTLIFT_PYTHON" check_v2_results.py
```

The result checker reports:

- logical run counts;
- leakage-audit status;
- whether CLIP was recomputed;
- counterfactual augmentation results;
- uncertainty baselines;
- harm-aware gate results;
- feature ablations;
- AVerImaTeC audit metrics;
- training-only counterfactual selection.

---

## Generate quantitative figures

```bash
"$TRUSTLIFT_PYTHON" src/make_v2_figures.py
```

Generated PNG and PDF files are written to:

```text
figures_v2/
```

Main figures:

1. Counterfactual augmentation;
2. Risk baselines versus harm-aware gates;
3. Gate feature ablations;
4. AVerImaTeC external audit;
5. Key result summary.

---

## Generate qualitative figures

AVerImaTeC qualitative analysis:

```bash
"$TRUSTLIFT_PYTHON" src/make_v2_qualitative.py
```

VERITE qualitative analysis using locally available images:

```bash
"$TRUSTLIFT_PYTHON" \
  src/make_verite_qualitative_from_downloaded.py
```

Outputs are written to:

```text
qualitative_v2/
```

VERITE raw images are not redistributed. Qualitative panels therefore use only images available in the local dataset installation.

---

## Experiment inventory

The repository contains three experiment generations.

### Initial pipeline

```bash
bash run_cpu.sh
```

Includes:

- baseline classifiers;
- initial TrustLift gate;
- basic ablations;
- original counterfactual analysis.

### Corrected pipeline

```bash
bash run_corrected_cpu.sh
```

Adds:

- leakage-free connected-component folds;
- corrected binary probability handling;
- training-only calibration;
- corrected counterfactual donors;
- explicit sanity reports.

### V2 rescue pipeline

```bash
bash run_v2_cpu.sh
```

Adds:

- counterfactual training augmentation;
- false-reassurance-specific gate targets;
- confidence, entropy, margin, similarity, and swap baselines;
- logistic, histogram-gradient-boosting, and random-forest gates;
- gate feature ablations;
- fixed-coverage harm-aware evaluation;
- external AVerImaTeC audit.

The V2 plan contains **180 lightweight logical runs**:

| Block | Runs |
|---|---:|
| Counterfactual augmentation | 40 |
| Risk baselines | 50 |
| Gate models | 30 |
| Gate feature ablations | 40 |
| AVerImaTeC audit | 20 |
| **Total** | **180** |

---

## Metrics

TrustLift reports both conventional verification metrics and harm-aware selective metrics.

### Verification

- Macro-F1;
- balanced accuracy;
- positive-class PR-AUC;
- ROC-AUC;
- Expected Calibration Error;
- Brier score.

### Harm-aware triage

- harmful-error AUROC;
- harmful-error AUPRC;
- false reassurance rate;
- false reassurance at fixed coverage;
- harmful-error capture at fixed coverage;
- risk–coverage behavior;
- Area Under the Risk–Coverage Curve.

### Counterfactual robustness

- hard-swap detection rate;
- random-swap detection rate;
- original-to-swap probability shift;
- counterfactual disagreement;
- persuasion-lift change.

---

## Interpretation

TrustLift is not designed to maximize ordinary classification accuracy at every operating point.

Its intended role is narrower and operationally important:

> identify misleading cases that the underlying verifier accepts with unjustified confidence.

The experiments show that the strongest gains appear on fine-grained 3-way verification, where ordinary confidence is insufficient to identify false reassurance. On the easier binary task, confidence is already competitive, although harm-aware gates still improve harmful-error AUROC and AUPRC.

On AVerImaTeC, confidence is an unusually strong signal because the external audit is dominated by refuted claims with evidence-rich textual context. This result illustrates that the source of multimodal risk depends on the benchmark and verification setting.

---

## Limitations

- VERITE is small and uses released frozen embeddings.
- AVerImaTeC is strongly imbalanced.
- Raw datasets and model weights are not included.
- Counterfactual swaps approximate plausible contextual manipulation but do not model every persuasion strategy.
- False-reassurance labels are derived from model decisions rather than direct human severity ratings.
- Selective abstention requires a downstream human-review process to create operational value.
- Results should be interpreted as a focused harm-aware audit rather than a universal misinformation detector.

---

## Reproducibility notes

- Fixed CPU execution is used for the reported pipelines.
- Random seeds and fold assignments are saved with the outputs.
- Fold-level metrics are retained, not only aggregate summaries.
- Leakage audits are included for each corrected task.
- Training-only model and augmentation selection are recorded.
- Logs and experiment plans are included.
- Raw data, pretrained weights, and local caches are intentionally excluded.

---



## Acknowledgements

TrustLift builds on:

- **AVerImaTeC** for real-world multimodal fact-checking;
- **VERITE** for truthful, miscaptioned, and out-of-context verification;
- **CLIP** representations for lightweight image–text analysis;
- scikit-learn models for CPU-friendly verification and selective gating.

Dataset licenses and usage restrictions remain with their original providers.

