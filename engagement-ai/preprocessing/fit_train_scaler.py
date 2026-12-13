"""
fit_train_scaler.py
===================
Phase 3B -- Train-Only Normalization for the Canonical F=16 Feature Schema

Fits a per-feature z-score scaler EXCLUSIVELY on valid real training frames
(mask == 1) from the canonical daisee_sequences/train/ NPZ files.

Rules enforced:
  - Only train split sequences are used.
  - Validation and Test sequences are NEVER touched.
  - AMI, old 136-D NPZ, synthetic data are NEVER used.
  - Only frames with mask == 1 contribute to scaler statistics.
  - Padding / missing-face frames (mask == 0) are EXCLUDED.
  - 'face_present' (index 15) and 'face_quality' (index 14) are binary/bounded
    [0,1] features; their statistics are recorded but normalization at inference
    time is optional and clearly documented.

Output:
  engagement-ai/configs/video_train_scaler.json

The scaler JSON stores:
  - schema_version
  - scaler_version
  - feature_names (ordered, must match video_feature_schema.json)
  - feature_dim
  - split_used          = "train"
  - n_clips_scanned
  - n_valid_frames_per_feature
  - mean_per_feature
  - std_per_feature     (std of 0.0 is replaced with 1.0 to avoid division by zero)
  - min_per_feature     (diagnostic, not used for normalization)
  - max_per_feature     (diagnostic, not used for normalization)
  - normalization_formula: "z = (x - mean) / std"
  - excluded_from_normalization: []  (all 16 features ARE normalized)
  - notes

Usage:
  python preprocessing/fit_train_scaler.py
  python preprocessing/fit_train_scaler.py --dry-run   (print stats without saving)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

# Fix Windows console encoding
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_BASE     = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\daisee_sequences")
CONFIGS_DIR  = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\configs")
SCALER_PATH  = CONFIGS_DIR / "video_train_scaler.json"
SCHEMA_PATH  = CONFIGS_DIR / "video_feature_schema.json"

# ---------------------------------------------------------------------------
# Constants — must match extract_daisee_sequences.py exactly
# ---------------------------------------------------------------------------
SCHEMA_VERSION   = "2.0"
SCALER_VERSION   = "1.0"
FEATURE_DIM      = 16
SEQ_LEN          = 32

FEATURE_NAMES = [
    "head_yaw", "head_pitch", "head_roll",
    "eye_aspect_ratio_left", "eye_aspect_ratio_right",
    "mouth_aspect_ratio",
    "approx_gaze_x", "approx_gaze_y",
    "eyebrow_raise_left", "eyebrow_raise_right",
    "face_centroid_x", "face_centroid_y", "face_bbox_area",
    "landmark_motion",
    "face_quality",   # geometric heuristic -- NOT confidence
    "face_present",
]
assert len(FEATURE_NAMES) == FEATURE_DIM


def main():
    parser = argparse.ArgumentParser(description="Fit train-only z-score scaler on canonical F=16 features")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute and print statistics but do NOT save the scaler file")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing scaler if present")
    args = parser.parse_args()

    print("=" * 68)
    print("Phase 3B -- Canonical Train Scaler Fitting")
    print("=" * 68)
    print(f"Train sequences dir : {OUT_BASE / 'train'}")
    print(f"Output scaler path  : {SCALER_PATH}")
    print(f"Schema version      : {SCHEMA_VERSION}")
    print(f"Feature dim (F)     : {FEATURE_DIM}")
    print()

    if SCALER_PATH.exists() and not args.overwrite and not args.dry_run:
        print(f"[WARN] Scaler already exists at {SCALER_PATH}.")
        print("       Pass --overwrite to replace it.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Scan all train NPZ files
    # ------------------------------------------------------------------
    train_dir = OUT_BASE / "train"
    if not train_dir.exists():
        print(f"[ERROR] Train sequences directory not found: {train_dir}")
        sys.exit(1)

    npz_files = sorted(train_dir.glob("*.npz"))
    n_total = len(npz_files)
    print(f"NPZ files found     : {n_total}")
    if n_total == 0:
        print("[ERROR] No train sequences found. Run Phase 3A first.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Welford online algorithm for mean/variance (memory efficient)
    # Accumulates statistics over all valid (mask==1) frames without
    # loading the entire dataset into RAM.
    # ------------------------------------------------------------------
    count   = np.zeros(FEATURE_DIM, dtype=np.int64)    # valid frame count per feature
    mean    = np.zeros(FEATURE_DIM, dtype=np.float64)
    M2      = np.zeros(FEATURE_DIM, dtype=np.float64)  # sum of squared deviations
    feat_min = np.full(FEATURE_DIM, np.inf,  dtype=np.float64)
    feat_max = np.full(FEATURE_DIM, -np.inf, dtype=np.float64)

    n_corrupt   = 0
    n_skipped   = 0
    n_scanned   = 0
    n_valid_frames_total = 0
    n_zero_mask_total    = 0
    t0 = time.time()

    for i, npz_path in enumerate(npz_files):
        if i % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{i:5d}/{n_total}] scanned | valid frames so far: {n_valid_frames_total:,d} | elapsed {elapsed:.0f}s")

        try:
            data = np.load(str(npz_path), allow_pickle=False)
        except Exception as e:
            n_corrupt += 1
            print(f"  [CORRUPT] {npz_path.name}: {e}")
            continue

        # Verify this is a train sequence (safety check)
        try:
            split_stored = data["split"].item()
            if hasattr(split_stored, "decode"):
                split_stored = split_stored.decode("utf-8")
            if split_stored != "train":
                n_skipped += 1
                print(f"  [SKIP] {npz_path.name}: split='{split_stored}' is not 'train'")
                continue
        except Exception:
            pass  # If metadata missing, trust directory location

        features = data["features"]   # float32[32, 16]
        mask     = data["mask"]       # uint8[32]

        if features.shape != (SEQ_LEN, FEATURE_DIM):
            n_skipped += 1
            print(f"  [SKIP] {npz_path.name}: unexpected shape {features.shape}")
            continue

        # ------ Only process valid (mask==1) frames ------
        valid_idx = np.where(mask == 1)[0]
        zero_idx  = np.where(mask == 0)[0]
        n_valid_frames_total += len(valid_idx)
        n_zero_mask_total    += len(zero_idx)

        if len(valid_idx) == 0:
            continue  # all-masked window; skip

        valid_feats = features[valid_idx].astype(np.float64)  # shape (K, 16)

        # Welford update
        for row in valid_feats:
            count  += 1
            delta   = row - mean
            mean   += delta / count
            delta2  = row - mean
            M2     += delta * delta2

        # Diagnostic min/max
        feat_min = np.minimum(feat_min, valid_feats.min(axis=0))
        feat_max = np.maximum(feat_max, valid_feats.max(axis=0))

        n_scanned += 1

    elapsed = time.time() - t0
    print(f"\nScan complete in {elapsed:.1f}s")
    print(f"  Sequences scanned : {n_scanned}")
    print(f"  Skipped           : {n_skipped}")
    print(f"  Corrupt           : {n_corrupt}")
    print(f"  Valid frames used : {n_valid_frames_total:,d}")
    print(f"  Masked frames     : {n_zero_mask_total:,d} (excluded from scaler)")

    if n_valid_frames_total == 0:
        print("[ERROR] Zero valid frames found. Cannot fit scaler.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Compute std from M2 (Welford); replace std=0 with 1.0 (constant features)
    # ------------------------------------------------------------------
    variance = np.where(count > 1, M2 / (count - 1), 0.0)
    std      = np.sqrt(np.maximum(variance, 0.0))

    # Log any zero-std features (constant across entire training set)
    zero_std_features = [FEATURE_NAMES[i] for i in range(FEATURE_DIM) if std[i] == 0.0]
    if zero_std_features:
        print(f"\n[NOTE] Features with std=0 (constant): {zero_std_features}")
        print("       Their std will be stored as 1.0 to avoid division by zero at inference.")

    std_safe = np.where(std == 0.0, 1.0, std)

    # ------------------------------------------------------------------
    # Print per-feature statistics
    # ------------------------------------------------------------------
    print(f"\n{'Feature':<30} {'N valid':>10} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    print("-" * 90)
    for i, name in enumerate(FEATURE_NAMES):
        print(f"{name:<30} {int(count[i]):>10,d} {mean[i]:>12.5f} {std[i]:>12.5f} {feat_min[i]:>12.5f} {feat_max[i]:>12.5f}")

    # ------------------------------------------------------------------
    # Safety checks on statistics
    # ------------------------------------------------------------------
    print("\n[CHECKING] Scaler sanity...")
    errors = []
    for i, name in enumerate(FEATURE_NAMES):
        if not np.isfinite(mean[i]):
            errors.append(f"{name}: mean is not finite ({mean[i]})")
        if not np.isfinite(std[i]):
            errors.append(f"{name}: std is not finite ({std[i]})")
        if count[i] == 0:
            errors.append(f"{name}: count=0 -- no valid frames contributed")

    if errors:
        print("[ERROR] Scaler has invalid statistics:")
        for e in errors:
            print(f"   - {e}")
        sys.exit(1)
    print("[OK] All scaler statistics are finite and have valid frame counts.")

    # Policy B for face_present:
    # Because face_present is binary {0, 1} and all valid frames have value 1.0,
    # setting mean=0.0 and std=1.0 ensures:
    #   valid frames (mask=1): (1.0 - 0.0) / 1.0 = 1.0 (raw value preserved)
    #   masked frames (mask=0): (0.0 - 0.0) / 1.0 = 0.0 (raw zero preserved)
    # Masked multiplication `* mask[..., None]` strictly zeros out padded frames.
    mean_safe = np.copy(mean)
    mean_safe[15] = 0.0  # face_present policy B
    std_safe[15]  = 1.0  # face_present policy B

    # ------------------------------------------------------------------
    # Assemble scaler artifact
    # ------------------------------------------------------------------
    scaler_artifact = {
        "scaler_version"             : SCALER_VERSION,
        "schema_version"             : SCHEMA_VERSION,
        "split_used"                 : "train",
        "normalization_formula"      : "normalized = ((features - mean) / std) * mask[..., None]",
        "missing_face_policy"        : "mask==0 frames are EXCLUDED from scaler fitting. Masked frames must remain strictly zero vectors.",
        "feature_dim"                : FEATURE_DIM,
        "feature_names"              : FEATURE_NAMES,
        "n_clips_scanned"            : n_scanned,
        "n_valid_frames_total"       : int(n_valid_frames_total),
        "n_masked_frames_excluded"   : int(n_zero_mask_total),
        "mean_per_feature"           : {FEATURE_NAMES[i]: round(float(mean_safe[i]), 8) for i in range(FEATURE_DIM)},
        "std_per_feature"            : {FEATURE_NAMES[i]: round(float(std_safe[i]), 8) for i in range(FEATURE_DIM)},
        "mean_raw_per_feature"       : {FEATURE_NAMES[i]: round(float(mean[i]), 8) for i in range(FEATURE_DIM)},
        "std_raw_per_feature"        : {FEATURE_NAMES[i]: round(float(std[i]), 8) for i in range(FEATURE_DIM)},
        "min_per_feature"            : {FEATURE_NAMES[i]: round(float(feat_min[i]), 8) for i in range(FEATURE_DIM)},
        "max_per_feature"            : {FEATURE_NAMES[i]: round(float(feat_max[i]), 8) for i in range(FEATURE_DIM)},
        "n_valid_frames_per_feature" : {FEATURE_NAMES[i]: int(count[i]) for i in range(FEATURE_DIM)},
        "zero_std_features"          : zero_std_features,
        "notes": {
            "face_present" : "Policy B: mean=0.0, std=1.0 stored in mean_per_feature/std_per_feature. This preserves raw binary {0, 1} values without shifting valid frames to 0.0. Raw observed statistics on valid frames (mean=1.0, std=0.0) are recorded in mean_raw_per_feature and std_raw_per_feature.",
            "face_quality" : "Geometric heuristic [0,1], NOT a detector confidence. Normalization recorded; typical training clips score ~1.0, so std may be small.",
            "landmark_motion": "First valid frame per window always contributes 0.0 (no previous frame). This is correct behaviour, not a bug.",
            "masked_frames": "Frames with mask==0 have all-zero feature vectors by construction. They are EXCLUDED from scaler fitting. Downstream dataset loaders and inference engines MUST enforce: normalized = ((features - mean) / std) * mask[..., None] so masked frames remain strictly all-zero."
        }
    }

    # ------------------------------------------------------------------
    # Save or dry-run
    # ------------------------------------------------------------------
    if args.dry_run:
        print("\n[DRY-RUN] Statistics computed but NOT saved (--dry-run flag set).")
    else:
        CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        with open(SCALER_PATH, "w", encoding="utf-8") as f:
            json.dump(scaler_artifact, f, indent=2)
        print(f"\n[SAVED] Scaler written to: {SCALER_PATH}")

    print("\n[DONE] Phase 3B normalization complete.")
    print("STOP -- awaiting Phase-3 report review before Transformer training.")


if __name__ == "__main__":
    main()
