# Attention-Guided Fair Multi-Modal Chest X-Ray Classification

A fairness-aware chest X-ray classification study using Vision Transformers (ViT-B/16) on MIMIC-CXR-JPG, investigating race and gender subgroup disparities in diagnostic performance across five radiographic findings.

---

## Overview

Chest X-ray classifiers often report strong aggregate performance while masking clinically significant subgroup disparities. This project trains and evaluates a ViT-B/16 baseline on 79K+ PA-view chest radiographs, diagnoses race-conditioned false negative rate (FNR) gaps across five conditions, and benchmarks four fairness interventions — finding that loss-level corrections alone are insufficient when demographic information is structurally encoded in the learned representation.

---

## Key Findings

| Metric | Value |
|---|---|
| Baseline Macro-AUROC | 0.859 ± 0.002 |
| Mean Race FNR Gap | 0.159 |
| Mean Gender FNR Gap | 0.038 |
| Race vs Gender Gap Ratio | 4.16× |
| Fisher's Combined p-value (attention gap) | 7.52 × 10⁻⁷ |
| Worst Intersectional Subgroup | Hispanic-Female |
| Hispanic-Female Pneumonia FNR | 0.443 ± 0.048 |
| Best-Performing Subgroup | Asian-Male |

---

## Dataset

- **Source:** MIMIC-CXR-JPG linked with MIMIC-IV demographic metadata
- **View:** Posterior-Anterior (PA) only
- **Size:** ~79,000 images after filtering
- **Labels:** Atelectasis, Cardiomegaly, Edema, Pleural Effusion, Pneumonia (multi-label)
- **Demographics:** Race (White, Black, Hispanic, Asian), Gender
- **Split:** 80% train / 10% val / 10% test (patient-level, no leakage)
- **Seeds:** 5 independent runs for all reported metrics

---

## Methods

### Baseline
- ViT-B/16 initialized with ImageNet pretrained weights
- 5-output linear classification head (one per condition)
- Binary cross-entropy loss, AdamW, cosine LR scheduling, mixed precision
- Best checkpoint selected by validation macro-AUROC

### Fairness Evaluation
- Primary metric: False Negative Rate (FNR) gap across demographic subgroups
- Thresholds set per label using Youden's J statistic
- Intersectional analysis across race × gender subgroups
- Bootstrap CIs and permutation tests for statistical validation

### Attention Analysis
- CLS-token attention rollout across all 12 ViT encoder layers
- Lung region segmentation via PSPNet (torchxrayvision)
- Quantified attention mass inside vs. outside lung fields per race × condition cell

### Feature Probing
- Frozen ViT features (768-dim CLS token) used to train logistic regression probes
- Race prediction AUROC: 0.709–0.846 across groups
- Gender prediction AUROC: 0.979

### Fairness Interventions

| Method | AUROC | Race FNR Gap | Δ vs Baseline |
|---|---|---|---|
| Baseline | 0.859 ± 0.002 | 0.159 | — |
| Reweight α = 0.3 | 0.857 ± 0.002 | 0.156 | −0.003 |
| Reweight α = 1.0 | 0.843 ± 0.002 | 0.162 | +0.003 |
| GroupDRO | 0.843 ± 0.002 | 0.168 | +0.009 |
| BiomedCLIP-FT | 0.818 ± 0.003 | 0.169 | +0.010 |

No intervention achieves Pareto improvement over the baseline on both AUROC and fairness gap simultaneously.

---

## Core Results

- Race FNR gaps are statistically significant across all five conditions (all 95% CIs exclude zero)
- Largest condition gap: Atelectasis (0.194 ± 0.042)
- Attention rollout shows all 20 race × condition cells under-attend to the lungs (0.22–0.29) relative to the anatomical reference (0.335)
- White patients consistently receive the highest in-lung attention (ranked highest in 24/25 seed × condition combinations)
- Hispanic-Female is the worst-performing intersectional subgroup in 3/5 conditions (p = 0.017)
- Demographic identity is structurally encoded in frozen ViT features — explaining why loss-level interventions fail

---

## Tech Stack

- **Framework:** PyTorch
- **Model:** ViT-B/16 (ImageNet pretrained), BiomedCLIP
- **Segmentation:** PSPNet via torchxrayvision
- **Interpretability:** Attention Rollout, t-SNE, Linear Probing
- **Compute:** Google Colab (NVIDIA T4), Stony Brook SeaWulf HPC
- **Dataset:** MIMIC-CXR-JPG + MIMIC-IV (PhysioNet access required)

---

## Authors

Keun Young Yoon, Zhenwei Liao, Yu-Kai Lee, Ishaan Reddy
Stony Brook University — AMS 563: Medical Image Analysis
