# Phase 9: Model Error Analysis & Controlled Improvement Final Report

**Date**: 2026-09-08 01:20:00  
**Active Production Checkpoint**: `video_temporal_transformer_daisee_v1.pt` (SHA-256: `2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9`) — **FROZEN, ACTIVE & RETAINED**  
**Experimental Candidate Checkpoint**: `video_temporal_transformer_daisee_v2.pt` (SHA-256: `6c79d089dc89aa77a7ccf4390e03147191adbeda4d68387570a847df147e9961`) — **EXPERIMENTAL ARTIFACT ONLY (NOT PROMOTED)**  
**Architecture**: `VideoTemporalTransformer` (400,644 parameters, fixed)  
**Feature Schema**: Canonical v2.0 (F=16, T=32, frozen scaler `video_train_scaler.json`)  
**Final Phase 9 Decision**: `PHASE 9: BASELINE RETAINED`  

---

## 1. Executive Summary & Final Model Decision

Phase 9 executed a rigorous diagnostic and controlled improvement investigation into the video-only engagement pipeline:
- **Phase 9A (Baseline Error Analysis)**: Revealed that over 80% of classification errors are adjacent-class confusions (Low $\leftrightarrow$ High, High $\leftrightarrow$ Very High), driven by DAiSEE's extreme class imbalance (~44:1 support ratio) and perceptual boundary ambiguity.
- **Phase 9B (Calibration Analysis)**: Quantified that the baseline model exhibited systematic minority-class overconfidence and calibration drift.
- **Phase 9C (Feature Importance)**: Confirmed that head orientation (pitch, yaw) and eye openness (EAR, gaze) provide the strongest discriminative signals, acting as visual engagement proxies.
- **Phase 9D (Controlled Loss Experiments)**: Explored 4 loss strategies on an internal Development holdout. Candidate D (Ordinal Auxiliary Loss: CE + 0.5 * MSE + class weights) won the development phase with Dev Macro F1 of 50.63% and Accuracy of 59.54%.
- **Phase 9E (Official Benchmark & Decision)**: Evaluated Candidate D against the official Validation set (7,145 sequences) and official Test set (8,920 sequences, evaluated once for unbiased reporting).

### Final Decision: `PHASE 9: BASELINE RETAINED`
While Candidate D (v2) achieved higher raw Accuracy on both Validation (+2.73% clip) and Test (+3.36% clip), it **failed to improve the primary selection metric: Macro F1**.
- **Official Validation Clip Macro F1**: v1 = **27.42%** vs v2 = **26.83%** (v2 reduced Macro F1 by -0.59%).
- **Official Test Clip Macro F1**: v1 = **35.37%** vs v2 = **27.92%** (v2 substantially decreased Macro F1 by -7.45%).

Because Macro F1 across all four engagement classes is the non-negotiable primary metric to protect minority classes from majority collapse, **Candidate v2 is NOT promoted to production**. `checkpoints/video_temporal_transformer_daisee_v1.pt` is **retained as the sole active/live model**.

---

## 2. Technical Investigation: Development Split Discrepancy

### The Discrepancy
- **Phase 4 Baseline**: 362 development clips (1,810 sequences).
- **Phase 9D Experiments**: 345 development clips (1,725 sequences).
- **Difference**: Exactly 17 clips (85 sequences) absent from Phase 9D development holdout.

### Root Cause Analysis
A full code and data audit revealed the exact technical cause:
1. **Phase 4 Training Context**: At the time Phase 4 was executed, `splits/daisee_sequences_manifest.json` contained **only the Train split** (3,618 clips, 18,090 sequences).
   - In `create_clip_level_dev_split(manifest_path, dev_ratio=0.1, seed=42)`, the function collected all clips present in the manifest (3,618 clips).
   - Sampling 10% stratified by label yielded $\text{round}(3,618 \times 0.1) =$ **362 clips (1,810 sequences)**.
2. **Phase 8B Manifest Expansion**: In Phase 8B, the newly extracted official Validation (1,429 clips) and Test (1,784 clips) sets were appended to the canonical manifest, expanding it to **6,831 total clips (34,155 sequences)**.
3. **Phase 9D Function Call**: `create_clip_level_dev_split()` was designed to inspect `manifest_path` without filtering by `split == "train"`.
   - Consequently, in Phase 9D, the 10% sampling was applied over the **entire 6,831-clip manifest**, selecting **683 total clips**.
   - Breakdown of those 683 sampled clips: **345 from Train**, 181 from Test, and 157 from Validation.
   - When `DAiSEESequenceDataset(split="train", clip_ids=dev_clips)` was subsequently instantiated, its internal filter (`item.get("split") == self.split`) strictly retained only the clips belonging to the Train split: exactly **345 clips (1,725 sequences)**.
4. **Data Integrity Verification**:
   - 0 corrupted files, 0 missing NPZ files, 0 mask filtering exclusions, 0 participant leakage.
   - All 18,090 Train sequences remain present and intact on disk.
   - **Conclusion on Experiment A**: Experiment A was trained on 3,273 clips (16,365 seqs) and evaluated on 345 clips (1,725 seqs), whereas Phase 4 was trained on 3,256 clips (16,280 seqs) and evaluated on 362 clips (1,810 seqs). Therefore, **Experiment A is an independent reproduction under a slightly shifted 10% partition, not a bitwise identical-split reproduction**.

---

## 3. Phase 9D Controlled Experiments Summary

All 4 experiments used the fixed `VideoTemporalTransformer` architecture (400,644 parameters), canonical features ($F=16, T=32$), frozen scaler `video_train_scaler.json`, and were evaluated on the 345-clip internal development holdout:

| Exp | Loss Strategy | Dev Acc | Balanced Acc | Dev Macro F1 | Weighted F1 | Best Epoch | Decision Status |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | CE + class weights (reproduction) | 57.91% | 47.86% | 47.51% | 56.72% | 1 | Repro Baseline (Dev F1 = 47.51%) |
| **B** | Focal Loss ($\gamma=2$) + class weights | 54.72% | 52.38% | 47.02% | 54.64% | 2 | Higher Low-recall (37.1%), lower F1 |
| **C** | Label Smoothing ($\epsilon=0.1$) + class weights | 2.32% | 23.81% | 7.22% | 1.69% | 5 | Degraded (uniform prior collapsed) |
| **D** | **Ordinal Aux Loss (CE + 0.5*MSE) + class weights** | **59.54%** | **50.59%** | **50.63%** | **59.33%** | **4** | **Selected for Official Benchmark** |

---

## 4. Official Evaluation: v1 Baseline vs v2 Candidate

Candidate D was packaged as `checkpoints/video_temporal_transformer_daisee_v2.pt` and benchmarked against the official splits:

### A. Official Validation Split (7,145 sequences, 1,429 clips)

| Level | Metric Name | v1 Baseline (Active) | v2 Candidate (Experimental) | Absolute Delta | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sequence** | Accuracy | 41.02% | **43.86%** | +2.84% | Accuracy Improved |
| **Sequence** | Macro F1 | **27.31%** | 26.82% | -0.49% | **Primary Metric Decreased** |
| **Sequence** | Balanced Accuracy | **29.19%** | 27.42% | -1.77% | Decreased |
| **Sequence** | Weighted F1 | 43.17% | **44.00%** | +0.83% | Improved |
| **Clip** | Accuracy | 41.78% | **44.51%** | +2.73% | Accuracy Improved |
| **Clip** | Macro F1 | **27.42%** | 26.83% | -0.59% | **Primary Metric Decreased** |
| **Clip** | Balanced Accuracy | **29.48%** | 27.33% | -2.15% | Decreased |
| **Clip** | Weighted F1 | 43.77% | **44.56%** | +0.79% | Improved |

### B. Official Test Split (8,920 sequences, 1,784 clips — Evaluated ONCE)

| Level | Metric Name | v1 Baseline (Active) | v2 Candidate (Experimental) | Absolute Delta | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sequence** | Accuracy | 45.91% | **48.73%** | +2.82% | Accuracy Improved |
| **Sequence** | Macro F1 | **31.64%** | 27.78% | -3.86% | **Primary Metric Decreased** |
| **Sequence** | Balanced Accuracy | **35.61%** | 28.28% | -7.33% | Decreased |
| **Sequence** | Weighted F1 | 47.11% | **48.99%** | +1.88% | Improved |
| **Clip** | Accuracy | 46.36% | **49.72%** | +3.36% | Accuracy Improved |
| **Clip** | Macro F1 | **35.37%** | 27.92% | -7.45% | **Primary Metric Substantially Decreased** |
| **Clip** | Balanced Accuracy | **38.37%** | 28.34% | -10.03% | Decreased |
| **Clip** | Weighted F1 | 47.44% | **49.61%** | +2.17% | Improved |

---

## 5. Performance Trade-off Analysis

The evaluation demonstrates a clear and consistent empirical trade-off:
1. **Why v2 gained in raw Accuracy**:
   - The ordinal MSE loss heavily penalizes distant predictions, encouraging the model to predict closer to the central mass of the distribution (High and Very High, which constitute ~88% of all samples).
   - This conservative pull reduced non-adjacent errors to just 9.8% on Test, boosting overall accuracy to 48.73% (seq) and 49.72% (clip).
2. **Why v2 decreased in Macro F1**:
   - Because predictions were pulled towards the dominant adjacent majority classes, recall and precision for the rare minority classes (Very Low: 20 test sequences, Low: 420 test sequences) declined.
   - Since Macro F1 weights all 4 classes equally, the drop in minority-class precision and recall directly lowered Macro F1 from 35.37% to 27.92% on Test.

---

## 6. System Safeguards & Production Architecture

| Component | Asset / URL | Verification Status | Operational Role |
| :--- | :--- | :---: | :--- |
| **Active Live Checkpoint** | `video_temporal_transformer_daisee_v1.pt` | SHA-256: `2b32b6f0...` | **SOLE ACTIVE PRODUCTION MODEL** |
| **Experimental Artifact** | `video_temporal_transformer_daisee_v2.pt` | SHA-256: `6c79d089...` | **RESEARCH ARTIFACT ONLY (NOT SERVED)** |
| **Train Scaler** | `configs/video_train_scaler.json` | SHA-256: `66e282b8...` | **FROZEN (Fit strictly on Train)** |
| **FastAPI Microservice** | `http://127.0.0.1:8002/health` | **HTTP 200 OK** | Serves v1.pt exclusively |
| **Express Backend** | `http://localhost:4000/health` | **HTTP 200 OK** | Production WebSocket/REST gateway |
| **Next.js Web Client** | `http://localhost:3000` | **HTTP 200 OK** | Production User Interface |

### Operational Guarantees
- Zero code modifications were made to `app/main.py`, `app/model.py`, Express routes, or frontend components.
- The official Test set was accessed strictly once for this benchmark and is locked against any further experimentation.
- No retraining, fine-tuning, or threshold adjusting will take place on Test data.

---

## 7. Conclusion

`PHASE 9: BASELINE RETAINED`

Although Candidate v2 demonstrated superior raw accuracy (+2.73% Val clip, +3.36% Test clip), superior ordinal error locality (90.2% adjacent), and superior calibration (ECE = 0.0515), it failed the governing acceptance criterion: Macro F1. Specifically, it reduced official Validation Macro F1 by -0.59% and Test Macro F1 by -7.45%.

In accordance with scientific rigor and project governance, **v1 is retained as the sole production model**, and **v2 remains an archived experimental artifact**.