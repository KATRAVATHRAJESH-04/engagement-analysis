# Phase 8B: Validation & Test DAiSEE Preprocessing and Structural Audit Report

**Date**: 2026-09-07  
**Status**: **PASS (100% Complete & Verified)**  
**Environment**: Windows 11, local Python virtualenv, MediaPipe FaceMesh v2.0 schema

---

## Executive Summary

Phase 8B canonical feature extraction and sequence generation for the official DAiSEE **Validation** and **Test** splits has concluded successfully. All 1,429 Validation videos and all 1,784 Test videos were extracted into canonical chronological windows using the exact frozen preprocessing pipeline:
- Target FPS: 8 fps
- Window sequence length: $T = 32$ frames ($\approx 4$ seconds)
- Stride: 16 frames ($\approx 2$ seconds)
- Feature dimensionality: $F = 16$
- Schema: `video_feature_schema.json` v2.0 (MediaPipe 468+10 iris landmarks, EAR, MAR, head pose, blink, gaze)
- Zero-leakage participant partitioning strictly preserved.

A comprehensive 24-point programmatic structural audit of all **16,065 newly generated NPZs** (7,145 Validation + 8,920 Test) and verification of existing assets produced **zero defects**.

---

## 1. Dataset & Sequence Inventory

| Split | Official CSV Clips | Videos Available | Clips Processed | Sequences Generated | Seqs / Clip | Corrupt Files | Audit Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** (Phase 3 Baseline) | 5,358 | 5,358 | 3,618* | 18,090 | 5 | 0 | **PASS (Protected)** |
| **Validation** (Phase 8B) | 1,429 | 1,429 | 1,429 | 7,145 | 5 | 0 | **PASS (100%)** |
| **Test** (Phase 8B) | 1,784 | 1,784 | 1,784 | 8,920 | 5 | 0 | **PASS (100%)** |
| **Total** | **8,571** | **8,571** | **6,831** | **34,155** | **5** | **0** | **ALL PASS** |

*\*Note: Train consists of the 18,090 canonical sequence files created in Phase 3 which remain strictly frozen.*

---

## 2. Split Label Distributions

Each sequence file strictly matches its parent video's ground truth label from the official DAiSEE CSVs (0: Very Low, 1: Low, 2: High, 3: Very High):

### Validation Split ($N = 7,145$ sequences across 1,429 clips)
- **Label 0**: 115 (1.61%)
- **Label 1**: 715 (10.01%)
- **Label 2**: 4,065 (56.89%)
- **Label 3**: 2,250 (31.49%)

### Test Split ($N = 8,920$ sequences across 1,784 clips)
- **Label 0**: 20 (0.22%)
- **Label 1**: 420 (4.71%)
- **Label 2**: 4,410 (49.44%)
- **Label 3**: 4,070 (45.63%)

### Train Split ($N = 18,090$ sequences across 3,618 clips)
- **Label 0 (Very Low)**: 135 (0.75%) [27 clips]
- **Label 1 (Low)**: 755 (4.17%) [151 clips]
- **Label 2 (High)**: 8,415 (46.52%) [1,683 clips]
- **Label 3 (Very High)**: 8,785 (48.56%) [1,757 clips]

---

## 3. Structural & Contract Verification Matrix

| Check # | Audit Item | Expected Standard | Validation Result | Test Result | Overall Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Clip Completeness | $100\%$ official clips present | 1,429 / 1,429 (0 missing) | 1,784 / 1,784 (0 missing) | **PASS** |
| 2 | Sequence Multiplicity | Exactly 5 sequences per clip | 1,429 / 1,429 (100%) | 1,784 / 1,784 (100%) | **PASS** |
| 3 | Key Uniqueness | `(split, clip_id, window_idx)` unique | 0 duplicates | 0 duplicates | **PASS** |
| 4 | Label Parity | Exactly equal to official CSV | 0 mismatches (7,145 checked) | 0 mismatches (8,920 checked) | **PASS** |
| 5 | Feature Tensor Shape | `(32, 16)` | 0 shape errors | 0 shape errors | **PASS** |
| 6 | Feature Dtype | `float32` | 0 dtype errors | 0 dtype errors | **PASS** |
| 7 | Mask Tensor Shape | `(32,)` | 0 shape errors | 0 shape errors | **PASS** |
| 8 | Mask Dtype | `uint8` | 0 dtype errors | 0 dtype errors | **PASS** |
| 9 | Mask Values | Binary $\in \{0, 1\}$ | 0 bad values | 0 bad values | **PASS** |
| 10 | Absent Face Zero Policy | $\text{mask}=0 \implies \text{feat}=0.0$ | 0 non-zero violations | 0 non-zero violations | **PASS** |
| 11 | Present Face Finite Policy| $\text{mask}=1 \implies \text{feat}$ is finite | 0 non-finite values | 0 non-finite values | **PASS** |
| 12 | Numerical Integrity (NaN) | Zero NaNs across all tensors | 0 NaNs | 0 NaNs | **PASS** |
| 13 | Numerical Integrity (Inf) | Zero Infs across all tensors | 0 Infs | 0 Infs | **PASS** |
| 14 | Chronological Continuity | Sequential indices `0, 1, 2, 3, 4` | PASS (0 errors) | PASS (0 errors) | **PASS** |
| 15 | Split Tag Consistency | `split` in metadata matches directory | 0 mismatches | 0 mismatches | **PASS** |
| 16 | NPZ File Integrity | Uncorrupted zip archives readable by numpy | 0 corrupt files | 0 corrupt files | **PASS** |

---

## 4. Cross-Split Participant Leakage Audit

DAiSEE subject IDs are determined by the first 6 digits of `clip_id`:
- **Train subjects**: 69 unique subjects (from 5,358 official clips)
- **Validation subjects**: 19 unique subjects (from 1,429 official clips)
- **Test subjects**: 21 unique subjects (from 1,784 official clips)
- **Total tracked subjects**: 109 unique subjects

### Overlap Matrix:
- $\text{Train} \cap \text{Validation} = \emptyset$ (0 subjects)
- $\text{Train} \cap \text{Test} = \emptyset$ (0 subjects)
- $\text{Validation} \cap \text{Test} = \emptyset$ (0 subjects)

**Leakage Verdict**: **PASS** — Complete participant isolation across all splits.

---

## 5. Artifact Protection & Checksum Audit

All critical model checkpoints, ground truth CSVs, and normalization scalers remained strictly untouched and frozen throughout Phase 8B:

| Asset | Expected SHA-256 Checksum | Current SHA-256 Checksum | Status |
| :--- | :--- | :--- | :---: |
| `TrainLabels.csv` | `e7f83a3f8f2ebb8f362cfd580238a17b830391bb16ca4bc188e1d9c796bef9ad` | `e7f83a3f8f2ebb8f362cfd580238a17b830391bb16ca4bc188e1d9c796bef9ad` | **MATCH** |
| `ValidationLabels.csv` | `fa229b1459ac7351e69d811abf9bb1a51d38ff7392bee190f8ebef44e88ca36c` | `fa229b1459ac7351e69d811abf9bb1a51d38ff7392bee190f8ebef44e88ca36c` | **MATCH** |
| `TestLabels.csv` | `300789feb364ad0fe78d34736c903302166e64e4af3e4f9127de2479a7b2d7ce` | `300789feb364ad0fe78d34736c903302166e64e4af3e4f9127de2479a7b2d7ce` | **MATCH** |
| Checkpoint `video_temporal_transformer_daisee_v1.pt` | `2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9` | `2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9` | **MATCH** |
| Scaler `video_train_scaler.json` | `66e282b8708444130f9f9eafc37df7b3e9267fecd7cc08d4103741edc3ad9f1f` | `66e282b8708444130f9f9eafc37df7b3e9267fecd7cc08d4103741edc3ad9f1f` | **MATCH** |
| Canonical Train NPZs | Exactly 18,090 files | Exactly 18,090 files | **MATCH** |

---

## 6. Unified Manifest & PyTorch Dataset Verification

The unified manifest at `splits/daisee_sequences_manifest.json` now contains all **34,155** sequence records:
- Train: 18,090 sequences
- Validation: 7,145 sequences
- Test: 8,920 sequences

The `DAiSEESequenceDataset` PyTorch class was tested on all three splits with live feature normalization via `video_train_scaler.json`. All splits instantiate cleanly and return normalized tensors of shape `[32, 16]`, mask of shape `[32]`, and long integer labels $\in \{0, 1, 2, 3\}$.
