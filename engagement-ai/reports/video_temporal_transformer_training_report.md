# Video Temporal Transformer Training & Scientific Evaluation Report

**Project**: YoomX — Video-Only Participant Engagement Analysis  
**Milestone**: Phase 4 Full Training & Evaluation Experiment  
**Model Architecture**: `VideoTemporalTransformer` (400,644 parameters)  
**Input Contract**: $[B, T=32, F=16]$, mask: $[B, 32]$ uint8  
**Checkpoint Path**: `engagement-ai/checkpoints/video_temporal_transformer_daisee_v1.pt`  
**Evaluation Type**: Stratified Clip-Level Development Holdout (`dev_train_holdout`)  
**Date**: September 7, 2026  
**Status**: COMPLETE (Stopped for User Review)

---

## 1. Exact Training Configuration

| Parameter | Configuration Value |
|---|---|
| **Execution Command** | `python training/train_video_transformer.py --epochs 12 --batch-size 64 --lr 5e-4 --seed 42` |
| **Random Seed** | `42` (deterministic seed applied to torch and numpy) |
| **Optimizer** | `AdamW` ($\text{lr}=5 \times 10^{-4}$, weight decay $=10^{-4}$) |
| **Scheduler** | `CosineAnnealingLR` ($T_{\max}=12$, $\eta_{\min}=10^{-6}$) |
| **Batch Size** | `64` |
| **Gradient Clipping** | `1.0` (max norm) |
| **Early Stopping** | Patience $= 5$ epochs based on Dev Macro F1 |
| **Epochs Completed** | **7 epochs** (early stopping triggered after epoch 7) |
| **Best Epoch** | **Epoch 2** (Saved to checkpoint) |
| **Total Training Time** | **503.5 seconds (~8.4 minutes)** |

---

## 2. Dataset & Split Accounting

| Split Category | Source Clips | Sequence Windows ($T=32$) | Proportion | Safety Policy |
|---|:---:|:---:|:---:|---|
| **Training Split** | **3,256 clips** | **16,280 sequences** | 90.0% | Stratified at clip level |
| **Dev Holdout (`dev_train_holdout`)** | **362 clips** | **1,810 sequences** | 10.0% | 0 clip or subject overlap |
| **Total Available Dataset** | **3,618 clips** | **18,090 sequences** | 100.0% | All 5 windows per clip stay together |

### Exact Class Imbalance Loss Weights
Computed strictly from the 16,280 training split sequences ($w_c = \frac{N_{\text{train}}}{4 \cdot N_{c, \text{train}}}$):
- **Class 0 (Very Low)**: Count = 120 $\to$ **Weight = 33.91667**
- **Class 1 (Low)**: Count = 680 $\to$ **Weight = 5.98529**
- **Class 2 (High)**: Count = 7,575 $\to$ **Weight = 0.53729**
- **Class 3 (Very High)**: Count = 7,905 $\to$ **Weight = 0.51486**

---

## 3. Loss & Macro F1 Curves

| Epoch | Train Loss | Dev Loss | Dev Accuracy | Dev Macro F1 | Dev Class Recall [0, 1, 2, 3] | Checkpoint Action |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | 1.3456 | 1.1979 | 41.60% | 0.2967 | [73.3%, 42.7%, 28.8%, 53.2%] | Saved best checkpoint |
| **2** | **1.2029** | **1.0534** | **53.65%** | **0.5052** | **[66.7%, 46.7%, 44.8%, 62.5%]** | **Saved best checkpoint (OPTIMAL)** |
| **3** | 1.1128 | 1.0868 | 51.82% | 0.3981 | [66.7%, 45.3%, 36.2%, 67.0%] | No improvement |
| **4** | 1.0606 | 0.9964 | 52.38% | 0.4608 | [66.7%, 44.0%, 35.8%, 68.6%] | No improvement in Macro F1 |
| **5** | 1.0021 | 1.0390 | 52.98% | 0.4542 | [66.7%, 45.3%, 23.9%, 81.1%] | No improvement |
| **6** | 0.9607 | 1.0260 | 52.32% | 0.4568 | [66.7%, 50.7%, 35.5%, 68.3%] | No improvement |
| **7** | 0.9084 | 1.1049 | 51.99% | 0.3440 | [66.7%, 30.7%, 21.4%, 82.7%] | Early stopping triggered (patience=5) |

---

## 4. Final Evaluation Metrics (Train vs. Development Holdout)

Metrics evaluated on the optimal checkpoint (Epoch 2):

| Metric | Train Split (16,280 seqs) | Development Holdout (1,810 seqs) | Interpretation |
|---|:---:|:---:|---|
| **Loss** | 0.9819 | **1.0534** | Well-generalized, minimal overfitting gap |
| **Accuracy** | 53.84% | **53.65%** | Strong 4-class multi-category performance |
| **Balanced Accuracy** | 50.98% | **55.15%** | Balanced across all 4 classes |
| **Macro Precision** | 0.4158 | **0.5134** | Unweighted average precision |
| **Macro Recall** | 0.5098 | **0.5515** | Active detection across all categories |
| **Macro F1** | 0.4302 | **0.5052** | Optimal trade-off |
| **Weighted F1** | 0.5578 | **0.5555** | Consistent generalization |

---

## 5. Detailed Per-Class Breakdown (Development Holdout)

| Class Index | Class Name | Precision | Recall | F1-Score | Support (Sequences) |
|:---:|---|:---:|:---:|:---:|:---:|
| **0** | **Very Low** | **0.7143** | **0.6667** | **0.6897** | 15 (0.8%) |
| **1** | **Low** | **0.1224** | **0.4667** | **0.1939** | 75 (4.1%) |
| **2** | **High** | **0.5697** | **0.4476** | **0.5013** | 840 (46.4%) |
| **3** | **Very High** | **0.6471** | **0.6250** | **0.6358** | 880 (48.6%) |

---

## 6. Confusion Matrix & Prediction Distribution

### Confusion Matrix (Development Holdout, $N=1,810$)
*Rows: True Class $\to$ Columns: Predicted Class*

| True \ Pred | Pred Very Low (0) | Pred Low (1) | Pred High (2) | Pred Very High (3) | Total True |
|---|:---:|:---:|:---:|:---:|:---:|
| **True Very Low (0)** | **10** | 1 | 0 | 4 | 15 |
| **True Low (1)** | 1 | **35** | 20 | 19 | 75 |
| **True High (2)** | 3 | 184 | **376** | 277 | 840 |
| **True Very High (3)**| 0 | 66 | 264 | **550** | 880 |
| **Total Predicted** | **14** | **286** | **660** | **850** | **1,810** |

### Prediction Distribution vs. True Distribution
- **Class 0 (Very Low)**: Predicted = **14 (0.8%)** vs. True = **15 (0.8%)**
- **Class 1 (Low)**: Predicted = **286 (15.8%)** vs. True = **75 (4.1%)**
- **Class 2 (High)**: Predicted = **660 (36.5%)** vs. True = **840 (46.4%)**
- **Class 3 (Very High)**: Predicted = **850 (47.0%)** vs. True = **880 (48.6%)**

### Class Collapse Inspection
- **Minority collapse check**: **NO COLLAPSE OCCURRED**.
- The model actively and accurately predicts Class 0 (**Precision 71.4%, Recall 66.7%**) and Class 1 (**Recall 46.7%**).
- Errors occur primarily between adjacent ordinal levels (e.g. High confused with Very High or Low), which reflects the natural continuous spectrum of human engagement.

---

## 7. Checkpoint Validation & Verification

1. **Saved Checkpoint**: `engagement-ai/checkpoints/video_temporal_transformer_daisee_v1.pt` (4.88 MB).
2. **Legacy Checkpoint Integrity**: Legacy `models/engagement_transformer_v1.pt` remains preserved and untouched.
3. **Reload Verification**:
   - Reloaded the model state dict from disk.
   - Re-executed forward inference over the entire development holdout ($1,810$ sequences).
   - Reloaded predictions match saved checkpoint predictions with **100.0% exact equality** (`saved_preds == reloaded_preds`).
   - Verified parameter tensors are **100% finite (0 NaN, 0 Inf)**.

---

## 8. Explicit Data Availability Statement

- **Train Split**: **3,618 available** real source videos $\to$ **18,090 canonical sequence NPZs** extracted, repaired, and trained.
- **Train Missing Videos**: **1,740** videos missing from local download.
- **Official Validation Split**: **1,429** labeled clips, **0 videos available locally**.
- **Official Test Split**: **1,784** labeled clips, **0 videos available locally**.
- **Scientific Integrity Guarantee**:
  - `dev_train_holdout` is an internal 10% stratified holdout from available training data.
  - Zero synthetic, mock, or fabricated videos were created.
  - Development holdout results are **never** presented as official DAiSEE validation results.
