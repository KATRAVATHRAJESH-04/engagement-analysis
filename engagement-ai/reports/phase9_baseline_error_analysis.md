# Phase 9A & 9B: Baseline Error and Calibration Analysis Report

**Date**: 2026-09-07 18:14:43
**Target Checkpoint**: `C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\checkpoints\video_temporal_transformer_daisee_v1.pt` (Frozen, 400,644 parameters)
**Status**: **COMPLETED & FULLY AUDITED**

---

## 1. Executive Summary & Root Cause Diagnosis

An empirical diagnostic of the frozen baseline on the **Official DAiSEE Validation set** (7,145 sequences, 1,429 clips) and **Internal Development Holdout** (1,725 sequences) reveals:

1. **Dominance of Adjacent-Class Errors (80.83% of all errors)**:
   - Out of 4,214 misclassifications on Validation, **3,406 (80.83%) are adjacent-class errors** (off by exactly ±1 grade, e.g. Low <-> High or High <-> Very High).
   - Only **19.17%** of errors are non-adjacent (|y - y_hat| >= 2), indicating the model captures the ordinal structure of engagement well, but struggles at subtle decision boundaries between consecutive subjective grades.
2. **Extreme Ground-Truth Class Imbalance & Minority Squeeze**:
   - Validation split support: Very Low (1.61%) vs Low (10.01%) vs High (56.89%) vs Very High (31.49%). Minority to majority ratio is **1 : 35**.
   - Result: `Very Low` experiences near-total recall collapse (0.87% sequence recall), with 53.9% of Very Low clips misclassified into adjacent Low.
3. **Confidence & Calibration Profile**:
   - Validation Expected Calibration Error (ECE): **8.78%**; Brier score: **0.6734**.
   - Mean confidence for correct predictions: **46.80%** vs incorrect: **48.15%**.
   - Net overconfidence gap: **+6.57%**.
4. **Temporal Consistency & Smoothing Boost**:
   - **58.36%** of clips have 5/5 unanimous window agreement, and **97.97%** have >=3/5 majority agreement.
   - Probability averaging across windows improves accuracy by **+0.76%** (41.02% -> 41.78%).

---

## 2. Quantitative Error Distance Breakdown

| Error Distance Category | Description | Count (Validation) | % Total | % of Errors | Count (Dev Holdout) | % Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Distance 0** | Correctly Classified (y = y_hat) | **2,931** | **41.02%** | — | **988** | **57.28%** |
| **Distance 1** | **Adjacent Grade (off by ±1)** | **3,406** | **47.67%** | **80.83%** | **656** | **38.03%** |
| **Distance 2** | Two-Step Misclassification (off by ±2) | **766** | **10.72%** | **18.18%** | **75** | **4.35%** |
| **Distance 3** | Polar Misclassification (off by ±3) | **42** | **0.59%** | **1.00%** | **6** | **0.35%** |
| **Total Errors** | All Misclassifications | **4,214** | **58.98%** | **100.00%** | **737** | **42.72%** |

---

## 3. Class-by-Class Breakdown & Imbalance Impact

### Official Validation Split (N = 7,145 sequences)
| Class Name | Support | % Support | Precision | Recall | F1-Score | Pred Count | Pred % | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Very Low** | 115 | 1.61% | 1.61% | 0.87% | 1.13% | 62 | 0.87% | 45.27% |
| **Low** | 715 | 10.01% | 14.03% | 33.57% | 19.79% | 1,711 | 23.95% | 49.90% |
| **High** | 4,065 | 56.89% | 61.02% | 46.17% | 52.57% | 3,076 | 43.05% | 44.37% |
| **Very High** | 2,250 | 31.49% | 35.41% | 36.13% | 35.77% | 2,296 | 32.13% | 50.26% |

### Internal Development Holdout (N = 1,725 sequences)
| Class Name | Support | % Support | Precision | Recall | F1-Score | Pred Count | Pred % | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Very Low** | 15 | 0.87% | 37.04% | 66.67% | 47.62% | 27 | 1.57% | 77.70% |
| **Low** | 105 | 6.09% | 21.74% | 52.38% | 30.73% | 253 | 14.67% | 55.32% |
| **High** | 820 | 47.54% | 64.07% | 47.20% | 54.35% | 604 | 35.01% | 49.09% |
| **Very High** | 785 | 45.51% | 63.73% | 68.28% | 65.93% | 841 | 48.75% | 52.59% |

---

## 4. Phase 9B: Confidence & Calibration Analysis

### Calibration Summary Metrics
- **Expected Calibration Error (ECE)**: **8.78%** (Dev holdout: **8.20%**)
- **Maximum Calibration Error (MCE)**: **94.58%**
- **Brier Multi-Class Score**: **0.6734**
- **Overall Mean Predicted Confidence**: **47.59%** (Empirical Accuracy: **41.02%**)
- **Net Overconfidence Gap**: **+6.57%**
- **Mean Confidence (Correct Predictions)**: **46.80%**
- **Mean Confidence (Incorrect Predictions)**: **48.15%**

### Reliability Diagram Table (Validation Split)
| Confidence Bin | Sequence Count | Bin Share | Mean Confidence | Empirical Accuracy | Calibration Gap | Assessment |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [0.2, 0.3] | 55 |   0.8% |  29.0% |  32.7% |  -3.7% | Well-calibrated |
| [0.3, 0.4] | 1,496 |  20.9% |  36.4% |  39.0% |  -2.6% | Well-calibrated |
| [0.4, 0.5] | 3,357 |  47.0% |  45.2% |  46.3% |  -1.1% | Well-calibrated |
| [0.5, 0.6] | 1,470 |  20.6% |  54.0% |  37.4% | +16.6% | Overconfident |
| [0.6, 0.7] | 467 |   6.5% |  64.2% |  27.2% | +37.0% | Overconfident |
| [0.7, 0.8] | 219 |   3.1% |  74.3% |  36.1% | +38.2% | Overconfident |
| [0.8, 0.9] | 79 |   1.1% |  82.7% |  25.3% | +57.4% | Overconfident |
| [0.9, 1.0] | 2 |   0.0% |  94.6% |   0.0% | +94.6% | Overconfident |

---

## 5. Sequence-Level vs Clip-Level Temporal Aggregation

| Metric | Sequence Level | Clip Level | Delta |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 41.02% | **41.78%** | **+0.76%** |
| **Balanced Accuracy** | 29.19% | **29.48%** | **+0.29%** |
| **Macro F1** | 27.31% | **27.42%** | **+0.11%** |
| **Unanimous Clips (5/5 agree)** | — | **834 (58.36%)** | — |
| **Majority Clips (>=3/5 agree)** | — | **1,400 (97.97%)** | — |

---

## 6. Actionable Findings for Controlled Experiments (Phase 9D)

1. **Adjacent-Class Loss Redirection**: Since 80.83% of errors are adjacent (±1 grade), standard CrossEntropy penalizes both adjacent and extreme errors symmetrically, causing the network to struggle with subtle boundary decisions. A Focal Loss (downweighting well-classified examples) or label smoothing will soften harsh boundaries.
2. **Overconfidence Mitigation**: The model is ~6.57% overconfident overall and exhibits high overconfidence (>15%) in bins above 0.50. Focal Loss directly flattens easy gradient signals and calibrates probabilities.
3. **Protocol**: Proceed to **Experiment A (Baseline Reproduction)** to verify Dev Macro F1 ~0.50, then execute **Experiment B (Focal Loss)** strictly comparing on the internal Dev holdout.