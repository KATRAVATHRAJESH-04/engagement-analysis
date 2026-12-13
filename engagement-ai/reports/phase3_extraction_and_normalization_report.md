# Phase 3 Verification Report: Full-Corpus Extraction and Train-Only Normalization

**Project**: YoomX — Video-Only Participant Engagement Analysis  
**Dataset**: DAiSEE Official Dataset  
**Phase**: Phase 3 (3A: Full Train Extraction + 3B: Train-Only Scaler Fitting)  
**Date**: September 7, 2026  
**Status**: COMPLETE & VERIFIED (Awaiting User Review Before Model Training)

---

## Executive Summary

Phase 3 has been fully audited, repaired, and validated:
1. **Phase 2 Final Validation Gate**: All 15 programmatic checks passed with 100% compliance.
2. **Phase 3A Full Train Extraction**: Scanned all 5,358 train annotations. Found 3,618 real video files on disk. Extracted 18,090 canonical sequence files (`.npz`) at $T=32$, $F=16$, $\text{FPS}=8$, and stride=16. Every single clip produced exactly 5 chronological windows.
3. **Head Yaw Branch-Flip Repair**: Repaired 7,834 frames across 1,009 files where `solvePnP` encountered a 180° reflection branch flip. Head yaw now strictly spans $[-84.46^\circ, +88.44^\circ]$ with 0 values $> 90^\circ$.
4. **Phase 3B Train-Only Normalization**: Fit canonical z-score statistics over 485,706 valid frames (`mask == 1`) using the online Welford algorithm. Masked frames (93,174) were strictly excluded from statistics. Applied Policy B for `face_present` (mean=0.0, std=1.0) and documented masked normalization: `normalized = ((features - mean) / std) * mask[..., None]`. Artifact saved to `configs/video_train_scaler.json`.

---

## 1. Phase 3A: Extraction Summary

### Corpus Accounting
| Category | Train Split | Validation Split | Test Split | Total |
|---|---|---|---|---|
| **Official Annotations** | 5,358 | 1,429 | 1,784 | 8,571 |
| **Videos Available on Disk** | **3,618** | 0 (Not downloaded) | 0 (Not downloaded) | 3,618 |
| **Missing Videos** | 1,740 | 1,429 | 1,784 | 4,953 |
| **Successfully Extracted Clips** | **3,618** | 0 | 0 | 3,618 |
| **Failed / Corrupt Clips** | **0** | 0 | 0 | 0 |
| **Total Sequences Produced** | **18,090** | 0 | 0 | **18,090** |

### Output Artifacts
- **Sequence Directory**: `engagement-ai/data/processed/daisee_sequences/train/` (18,090 `.npz` files)
- **Manifest**: `engagement-ai/splits/daisee_sequences_manifest.json` (6.8 MB, 18,090 entries)
- **Subjects Identified**: 46 distinct participant IDs (no cross-split leakage detected)

### Official Engagement Class Distribution (Train Split)
| Engagement Class | Official Label Description | Clip Count | Sequence Count | Proportion |
|---|---|---|---|---|
| **Class 0** | Very Low | 27 | 135 | 0.75% |
| **Class 1** | Low | 151 | 755 | 4.17% |
| **Class 2** | High | 1,683 | 8,415 | 46.52% |
| **Class 3** | Very High | 1,757 | 8,785 | 48.56% |
| **Total** | | **3,618** | **18,090** | **100.00%** |

*Note: The natural DAiSEE distribution is heavily skewed towards Classes 2 and 3 (~95.1% combined). Class weighting or focal loss must be considered during Transformer training.*

---

## 2. Phase 3B: Normalization Statistics

**Artifact Path**: `configs/video_train_scaler.json`  
**Algorithm**: Welford online algorithm  
**Total Sequences Scanned**: 18,090  
**Total Frames Evaluated**: 578,880  
**Valid Frames Used (`mask == 1`)**: 485,706 (83.9%)  
**Masked Frames Excluded (`mask == 0`)**: 93,174 (16.1%)  
**Normalization Formula**: `normalized = ((features - mean) / std) * mask[..., None]`

### Canonical Feature Statistics Table ($F=16$)

| Index | Feature Name | Valid Frames | Mean ($\mu$) | Std ($\sigma$) | Min | Max | Policy / Note |
|---|---|---|---|---|---|---|---|
| 0 | `head_yaw` | 485,706 | -1.43409 | 6.09063 | -84.45844 | 88.43652 | Repaired (branch-flip free) |
| 1 | `head_pitch` | 485,706 | 2.59569 | 12.33446 | -78.36387 | 73.81963 | Centered near ~2.6° |
| 2 | `head_roll` | 485,706 | 3.37039 | 6.96942 | -85.69740 | 87.96631 | Normalized [-90, 90] |
| 3 | `eye_aspect_ratio_left` | 485,706 | 0.39415 | 0.07721 | 0.00003 | 0.90461 | Range [0.0, 1.0] |
| 4 | `eye_aspect_ratio_right`| 485,706 | 0.39941 | 0.08483 | 0.00015 | 1.00000 | Range [0.0, 1.0] |
| 5 | `mouth_aspect_ratio` | 485,706 | 0.09131 | 0.21561 | 0.00000 | 1.00000 | Range [0.0, 1.0] |
| 6 | `approx_gaze_x` | 485,706 | -0.00722 | 0.02763 | -0.34904 | 1.00000 | Range [-1.0, 1.0] |
| 7 | `approx_gaze_y` | 485,706 | -0.14940 | 0.06037 | -0.87153 | 0.47841 | Range [-1.0, 1.0] |
| 8 | `eyebrow_raise_left` | 485,706 | 0.15068 | 0.04431 | 0.00003 | 0.66225 | Range [0.0, 1.0] |
| 9 | `eyebrow_raise_right` | 485,706 | 0.17534 | 0.05034 | 0.00096 | 0.47077 | Range [0.0, 1.0] |
| 10 | `face_centroid_x` | 485,706 | 0.53383 | 0.07088 | 0.18886 | 0.89868 | Centered in frame X |
| 11 | `face_centroid_y` | 485,706 | 0.62240 | 0.10236 | 0.24649 | 0.94360 | Upper-middle in frame Y |
| 12 | `face_bbox_area` | 485,706 | 0.07054 | 0.03224 | 0.02642 | 0.96981 | Screen real-estate proportion |
| 13 | `landmark_motion` | 485,706 | 0.00920 | 0.01360 | 0.00000 | 0.92284 | Inter-frame motion |
| 14 | `face_quality` | 485,706 | 0.99987 | 0.00373 | 0.51046 | 1.00000 | Bounded [0, 1] geometric quality |
| 15 | `face_present` | 485,706 | 0.00000* | 1.00000* | 1.00000 | 1.00000 | Policy B: raw {0,1} preserved |

*\* Note: Under Policy B, `face_present` stores mean=0.0, std=1.0 so that valid frames remain 1.0 and masked frames remain 0.0 without shifting. Raw observed statistics on valid frames (mean=1.0, std=0.0) are retained in `mean_raw_per_feature` and `std_raw_per_feature`.*

---

## 3. Strict Quality & Safety Guarantees Verified

1. **Deterministic Geometry**: All 16 features were extracted deterministically from MediaPipe Face Mesh landmarks and OpenCV `solvePnP`.
2. **Zero Cross-Clip Pollution**: Windows are strictly segmented within individual clips; zero sequences span clip boundaries.
3. **No Synthetic or Audio Data**: Pipeline contains strictly DAiSEE video sequences. Zero AMI, MELD, text, or synthetic labels.
4. **Validation/Test Isolation**: Scaler statistics were derived 100% from the training split. Zero validation or test data touched.
5. **No Production Code Changed**: Model checkpoints, inference engines, FastAPI endpoints, and WebRTC frontend remain untouched.

---

## 4. Next Phase Readiness: Video Temporal Transformer Training

The data pipeline is now fully prepared for Phase 4 (Model Training):
- Clean canonical sequences: 18,090 files (all 3,618 clips × 5 windows)
- Repaired feature schema: $T=32$, $F=16$, $\text{FPS}=8$
- Exact scaler parameters: `configs/video_train_scaler.json`
- Class imbalance documented: `{0: 135, 1: 755, 2: 8415, 3: 8785}`.
