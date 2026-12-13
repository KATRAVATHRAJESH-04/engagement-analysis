# Official DAiSEE Validation and Test Evaluation Report

**Date**: 2026-09-07 16:35:56  
**Evaluation Status**: **COMPLETED & FULLY AUDITED**  
**Execution Environment**: Local Windows x86_64, PyTorch CPU Inference  
**Model Checkpoint**: `C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\checkpoints\video_temporal_transformer_daisee_v1.pt`  
**Model Architecture**: `VideoTemporalTransformer` (400,644 parameters)  
**Trained Scaler**: `C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\configs\video_train_scaler.json` (Fitted strictly on Train split)

---

## 1. Executive Summary

This report documents the official, frozen evaluation of the **Video Temporal Transformer** on the complete official DAiSEE **Validation** (1,429 source videos, 7,145 sequences) and **Test** (1,784 source videos, 8,920 sequences) datasets.

- **Zero Retraining or Fine-Tuning**: Evaluated strictly with the frozen checkpoint `video_temporal_transformer_daisee_v1.pt`.
- **Zero Scaler Leakage**: The normalization scaler was fitted strictly on Train and was not updated with Validation or Test data.
- **Data Integrity & Contamination**: 0 clip overlap, 0 participant leakage across Train, Validation, and Test.
- **Reproducibility**: Tested with independent checkpoint reloads; 100% deterministic with max absolute probability difference $\le 10^{-7}$.

---

## 2. High-Level Performance Comparison

| Metric | Validation (Sequence-Level) | Validation (Clip-Level) | Test (Sequence-Level) | Test (Clip-Level) |
| :--- | :---: | :---: | :---: | :---: |
| **Total Evaluated** | 7,145 sequences | 1,429 clips | 8,920 sequences | 1,784 clips |
| **Accuracy** | **41.02%** | **41.78%** | **45.91%** | **46.36%** |
| **Balanced Accuracy** | 29.19% | 29.48% | 35.61% | 38.37% |
| **Macro Precision** | 28.02% | 27.87% | 32.42% | 37.63% |
| **Macro Recall** | 29.19% | 29.48% | 35.61% | 38.37% |
| **Macro F1** | **27.31%** | **27.42%** | **31.64%** | **35.37%** |
| **Weighted F1** | 43.17% | 43.77% | 47.11% | 47.44% |

---

## 3. Phase 8C — Official Validation Split Evaluation

- **Total Clips**: 1,429
- **Total Sequences**: 7,145 (Exactly 5 windows per clip)
- **Inference Time**: 7.479s (955.3 samples/sec)
- **Average Batch Latency**: 45.175 ms

### A. Sequence-Level Breakdown ($N = 7,145$)

#### Per-Class Performance
| Class Name | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 1.61% | 0.87% | 1.13% | 115 |
| **Low** | 14.03% | 33.57% | 19.79% | 715 |
| **High** | 61.02% | 46.17% | 52.57% | 4,065 |
| **Very High** | 35.41% | 36.13% | 35.77% | 2,250 |

#### Prediction Distribution vs Ground Truth
| Class | Actual Count | Actual % | Predicted Count | Predicted % |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 115 | 1.6% | 62 | 0.9% |
| **Low** | 715 | 10.0% | 1,711 | 23.9% |
| **High** | 4,065 | 56.9% | 3,076 | 43.1% |
| **Very High** | 2,250 | 31.5% | 2,296 | 32.1% |

#### Raw Confusion Matrix (Sequences)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 1 | 62 | 26 | 26 |
| **Low** | 14 | 240 | 270 | 191 |
| **High** | 31 | 891 | 1,877 | 1,266 |
| **Very High** | 16 | 518 | 903 | 813 |


#### Normalized Confusion Matrix (Recall per Class)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** |   0.9% |  53.9% |  22.6% |  22.6% |
| **Low** |   2.0% |  33.6% |  37.8% |  26.7% |
| **High** |   0.8% |  21.9% |  46.2% |  31.1% |
| **Very High** |   0.7% |  23.0% |  40.1% |  36.1% |


---

### B. Clip-Level Breakdown ($N = 1,429$ source videos)
*Aggregation Rule*: For each source video clip $i$, the 4-class predicted probability vectors $\mathbf{p}_{w}$ across all 5 chronological windows ($w \in \{0, 1, 2, 3, 4\}$) are averaged arithmetic-mean:
$$\bar{\mathbf{p}}_{i} = \frac{1}{5} \sum_{w=0}^{4} \mathbf{p}_{i, w}$$
The predicted clip label is $\hat{y}_{i} = \arg\max_{c} \bar{p}_{i, c}$.

#### Per-Class Performance
| Class Name | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 0.00% | 0.00% | 0.00% | 23 |
| **Low** | 14.62% | 34.97% | 20.62% | 143 |
| **High** | 61.36% | 47.85% | 53.77% | 813 |
| **Very High** | 35.51% | 35.11% | 35.31% | 450 |

#### Prediction Distribution vs Ground Truth (Clips)
| Class | Actual Clips | Actual % | Predicted Clips | Predicted % |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 23 | 1.6% | 8 | 0.6% |
| **Low** | 143 | 10.0% | 342 | 23.9% |
| **High** | 813 | 56.9% | 634 | 44.4% |
| **Very High** | 450 | 31.5% | 445 | 31.1% |

#### Raw Confusion Matrix (Clips)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 0 | 14 | 5 | 4 |
| **Low** | 3 | 50 | 55 | 35 |
| **High** | 3 | 173 | 389 | 248 |
| **Very High** | 2 | 105 | 185 | 158 |


---

## 4. Phase 8D — Official Test Split Evaluation

- **Total Clips**: 1,784
- **Total Sequences**: 8,920 (Exactly 5 windows per clip)
- **Inference Time**: 8.741s (1020.4 samples/sec)
- **Average Batch Latency**: 38.278 ms

### A. Sequence-Level Breakdown ($N = 8,920$)

#### Per-Class Performance
| Class Name | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 13.64% | 15.00% | 14.29% | 20 |
| **Low** | 9.84% | 35.48% | 15.41% | 420 |
| **High** | 54.09% | 58.84% | 56.36% | 4,410 |
| **Very High** | 52.13% | 33.12% | 40.50% | 4,070 |

#### Prediction Distribution vs Ground Truth
| Class | Actual Count | Actual % | Predicted Count | Predicted % |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 20 | 0.2% | 22 | 0.2% |
| **Low** | 420 | 4.7% | 1,514 | 17.0% |
| **High** | 4,410 | 49.4% | 4,798 | 53.8% |
| **Very High** | 4,070 | 45.6% | 2,586 | 29.0% |

#### Raw Confusion Matrix (Sequences)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 3 | 11 | 4 | 2 |
| **Low** | 8 | 149 | 162 | 101 |
| **High** | 8 | 672 | 2,595 | 1,135 |
| **Very High** | 3 | 682 | 2,037 | 1,348 |


#### Normalized Confusion Matrix (Recall per Class)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** |  15.0% |  55.0% |  20.0% |  10.0% |
| **Low** |   1.9% |  35.5% |  38.6% |  24.1% |
| **High** |   0.2% |  15.2% |  58.8% |  25.7% |
| **Very High** |   0.1% |  16.8% |  50.0% |  33.1% |


---

### B. Clip-Level Breakdown ($N = 1,784$ source videos)
*Aggregation Rule*: Arithmetic mean of predicted 4-class probabilities across 5 windows per clip $\rightarrow$ argmax.

#### Per-Class Performance
| Class Name | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 33.33% | 25.00% | 28.57% | 4 |
| **Low** | 9.87% | 35.71% | 15.46% | 84 |
| **High** | 54.41% | 60.20% | 57.16% | 882 |
| **Very High** | 52.89% | 32.56% | 40.30% | 814 |

#### Prediction Distribution vs Ground Truth (Clips)
| Class | Actual Clips | Actual % | Predicted Clips | Predicted % |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 4 | 0.2% | 3 | 0.2% |
| **Low** | 84 | 4.7% | 304 | 17.0% |
| **High** | 882 | 49.4% | 976 | 54.7% |
| **Very High** | 814 | 45.6% | 501 | 28.1% |

#### Raw Confusion Matrix (Clips)
| True \ Pred | Very Low | Low | High | Very High |
| :--- | :---: | :---: | :---: | :---: |
| **Very Low** | 1 | 2 | 1 | 0 |
| **Low** | 1 | 30 | 32 | 21 |
| **High** | 1 | 135 | 531 | 215 |
| **Very High** | 0 | 137 | 412 | 265 |


---

## 5. Numerical Integrity & Reliability Audit

| Audit Property | Validation Result | Test Result | Standard | Status |
| :--- | :---: | :---: | :---: | :---: |
| **NaN / Inf in Logits** | 0 | 0 | 0 | **PASS** |
| **NaN / Inf in Probabilities** | 0 | 0 | 0 | **PASS** |
| **Probabilities in $[0, 1]$** | 100% | 100% | 100% | **PASS** |
| **Probability Sums $= 1.0 \pm 10^{-5}$** | 100% | 100% | 100% | **PASS** |
| **Argmax Consistency** | 100% | 100% | 100% | **PASS** |
| **Corrupt / Failed Sequences** | 0 | 0 | 0 | **PASS** |

---

## 6. Reproducibility Test

- **Protocol**: Reloaded the checkpoint from disk into an independent model instance and evaluated a representative Validation subset ($N = 500$).
- **Prediction Mismatches**: **0**
- **Maximum Absolute Probability Difference**: **0.00e+00**
- **Reproducibility Verdict**: **PASS (Deterministic and numerically identical)**

---

## 7. Data Disclosure & Contamination Audit

1. **Training Baseline**:
   - Model was trained on the **3,618 Train source videos** available at the time of Phase 3 training (generating 18,090 canonical sequence files).
   - The 10% internal holdout used during training was an **internal development split** of the 3,618 clips and is **NOT** the official DAiSEE Validation set.
2. **Official Validation & Test Splitting**:
   - Official Validation: **1,429 source videos** (7,145 sequences) across 19 unique participants.
   - Official Test: **1,784 source videos** (8,920 sequences) across 21 unique participants.
   - Zero Validation or Test videos, sequences, or labels were observed during model training.
3. **Scaler Protection**:
   - Scaler `video_train_scaler.json` was fitted strictly on Train features.
   - Checksum verified identical before and after evaluation: `66e282b8708444130f9f9eafc37df7b3e9267fecd7cc08d4103741edc3ad9f1f` (**UNTOUCHED**).
4. **Checkpoint Protection**:
   - Checkpoint `video_temporal_transformer_daisee_v1.pt` verified identical before and after evaluation: `2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9` (**UNTOUCHED**).

---

## 8. Final Decision

$$\mathbf{OFFICIAL\ EVALUATION\ (PHASE\ 8C\ &\ 8D):\ COMPLETE\ &\ VERIFIED}$$
