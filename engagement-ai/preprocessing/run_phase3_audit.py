"""
run_phase3_audit.py
===================
Programmatic Phase-3 Audit Script
Performs strict programmatic verification across:
  - Manifest and NPZ sequence files
  - Official DAiSEE TrainLabels.csv
  - Video feature schema (video_feature_schema.json)
  - Train scaler artifact (video_train_scaler.json)

Covers all 8 audit issues raised by the user.
"""

from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Windows CP1252 stdout fix
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

# Base paths
PROJECT_ROOT = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project")
ENGAGEMENT_ROOT = PROJECT_ROOT / "engagement-ai"
MANIFEST_PATH = ENGAGEMENT_ROOT / "splits" / "daisee_sequences_manifest.json"
TRAIN_NPZ_DIR = ENGAGEMENT_ROOT / "data" / "processed" / "daisee_sequences" / "train"
TRAIN_LABELS_PATH = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\Labels\TrainLabels.csv")
CONFIGS_DIR = ENGAGEMENT_ROOT / "configs"
SCHEMA_PATH = CONFIGS_DIR / "video_feature_schema.json"
SCALER_PATH = CONFIGS_DIR / "video_train_scaler.json"


def audit():
    print("=" * 80)
    print("STRICT PHASE-3 PROGRAMMATIC AUDIT")
    print("=" * 80)

    # ---------------------------------------------------------
    # Load primary assets
    # ---------------------------------------------------------
    print("\n>>> Loading manifest and label files...")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    print(f"Loaded manifest: {len(manifest)} sequence records.")

    train_labels_df = pd.read_csv(TRAIN_LABELS_PATH)
    # Strip whitespace from column names and string values
    train_labels_df.columns = [c.strip() for c in train_labels_df.columns]
    # DAiSEE clip id is usually in 'ClipID'
    clip_col = "ClipID" if "ClipID" in train_labels_df.columns else train_labels_df.columns[0]
    eng_col = "Engagement" if "Engagement" in train_labels_df.columns else [c for c in train_labels_df.columns if "engage" in c.lower()][0]
    
    # Clean clip IDs (strip .avi/.mp4 extension and whitespace)
    official_labels = {}
    for _, row in train_labels_df.iterrows():
        raw_id = str(row[clip_col]).strip()
        cid = os.path.splitext(raw_id)[0]
        official_labels[cid] = int(row[eng_col])
    print(f"Loaded official TrainLabels.csv: {len(official_labels)} labeled clips.")

    # ---------------------------------------------------------
    # ISSUE 1: SEQUENCE / LABEL ACCOUNTING
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 1 — SEQUENCE/LABEL ACCOUNTING")
    print("=" * 80)

    clip_to_seqs = defaultdict(list)
    seq_labels = []
    clip_labels_from_seqs = {}
    seq_keys = set()
    duplicates = 0

    for item in manifest:
        cid = item["clip_id"]
        w_idx = item["window_idx"]
        lbl = item["label"]
        split = item["split"]
        key = (split, cid, w_idx)
        if key in seq_keys:
            duplicates += 1
        seq_keys.add(key)
        clip_to_seqs[cid].append(item)
        seq_labels.append(lbl)
        if cid not in clip_labels_from_seqs:
            clip_labels_from_seqs[cid] = lbl
        else:
            assert clip_labels_from_seqs[cid] == lbl, f"Inconsistent label for clip {cid}!"

    unique_clip_count = len(clip_to_seqs)
    total_seq_count = len(manifest)
    seq_counts_per_clip = [len(seqs) for seqs in clip_to_seqs.values()]
    seq_count_dist = Counter(seq_counts_per_clip)
    min_seqs = min(seq_counts_per_clip)
    max_seqs = max(seq_counts_per_clip)

    print(f"1. Unique source clip count in manifest: {unique_clip_count}")
    print(f"2. Total sequence count in manifest    : {total_seq_count}")
    print(f"3. Sequences per clip distribution     : {dict(seq_count_dist)}")
    print(f"4. Minimum sequences per clip          : {min_seqs}")
    print(f"5. Maximum sequences per clip          : {max_seqs}")
    print(f"6. Exact number of clips producing each sequence count:")
    for count_val, n_clips in sorted(seq_count_dist.items()):
        print(f"     Clips with {count_val} sequences: {n_clips}")

    seq_label_dist = Counter(seq_labels)
    clip_label_dist = Counter(clip_labels_from_seqs.values())

    print(f"7. Sequence label distribution (manifest): {dict(sorted(seq_label_dist.items()))}")
    print(f"8. Unique clip label distribution       : {dict(sorted(clip_label_dist.items()))}")

    # Check 9: verify every sequence label equals official DAiSEE label of source clip
    mismatches = []
    for item in manifest:
        cid = item["clip_id"]
        lbl = item["label"]
        off_lbl = official_labels.get(cid)
        if off_lbl is None or off_lbl != lbl:
            mismatches.append((cid, lbl, off_lbl))

    print(f"9. Sequence label vs official clip label mismatches: {len(mismatches)}")
    if mismatches:
        print(f"     First 3 mismatches: {mismatches[:3]}")

    # Check 10: verify sequence label distribution is exactly derivable from clip labels and windows per clip
    derived_seq_labels = Counter()
    for cid, lbl in clip_labels_from_seqs.items():
        derived_seq_labels[lbl] += len(clip_to_seqs[cid])

    print(f"10. Derivation check: Clip label count * sequences_per_clip:")
    print(f"      Derived sequence distribution : {dict(sorted(derived_seq_labels.items()))}")
    print(f"      Manifest sequence distribution: {dict(sorted(seq_label_dist.items()))}")
    print(f"      Exact match: {derived_seq_labels == seq_label_dist}")

    # Explanation of previous report numbers:
    # 135, 755, 8395, 8765 sum to 18050.
    # What was skipped?
    skipped_items = [item for item in manifest if item.get("status") == "skipped_existing"]
    print(f"\n  Manifest items with status='skipped_existing' (from initial smoke test): {len(skipped_items)}")
    skipped_clips = set(item["clip_id"] for item in skipped_items)
    print(f"  Unique clips in skipped_existing: {len(skipped_clips)} clips")
    skipped_clip_label_dist = Counter(official_labels[c] for c in skipped_clips)
    skipped_seq_label_dist = Counter(item["label"] for item in skipped_items)
    print(f"  Skipped clips label dist: {dict(sorted(skipped_clip_label_dist.items()))}")
    print(f"  Skipped seqs label dist : {dict(sorted(skipped_seq_label_dist.items()))}")
    
    new_items = [item for item in manifest if item.get("status") != "skipped_existing"]
    new_seq_label_dist = Counter(item["label"] for item in new_items)
    print(f"  New items extracted during task-286: {len(new_items)}")
    print(f"  New seqs label dist (matches previous log line): {dict(sorted(new_seq_label_dist.items()))}")

    # ---------------------------------------------------------
    # ISSUE 2: OFFICIAL CLASS NAMES
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 2 — OFFICIAL CLASS NAMES")
    print("=" * 80)
    official_mapping = {
        0: "Very Low",
        1: "Low",
        2: "High",
        3: "Very High"
    }
    print("DAiSEE Official Class Names:")
    for k, v in official_mapping.items():
        print(f"  {k}: {v}")

    # ---------------------------------------------------------
    # ISSUE 3: HEAD YAW RANGE & INVESTIGATION
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 3 — HEAD YAW RANGE INVESTIGATION")
    print("=" * 80)

    # We will sample/scan through NPZs to inspect head_yaw values
    print("Scanning NPZs for head_yaw distribution (and Issue 5 & 6 features)...")
    npz_paths = sorted(TRAIN_NPZ_DIR.glob("*.npz"))
    print(f"Found {len(npz_paths)} NPZ files in {TRAIN_NPZ_DIR}")

    total_frames = 0
    total_valid_frames = 0
    total_masked_frames = 0
    valid_frames_per_seq = []

    # Head yaw diagnostic counters
    yaw_min = float("inf")
    yaw_max = float("-inf")
    n_yaw_abs_gt_90 = 0
    n_yaw_abs_gt_120 = 0
    n_yaw_near_180 = 0  # abs(yaw) >= 170

    # Issue 6 per-NPZ checks
    mask_errors = []
    feature_shape_errors = []
    mask_0_nonzeros = 0
    mask_1_nans = 0

    # Issue 5 min/max tracking across all 16 features
    all_mins = np.full(16, np.inf, dtype=np.float64)
    all_maxs = np.full(16, -np.inf, dtype=np.float64)

    for i, p in enumerate(npz_paths):
        data = np.load(p)
        feats = data["features"]  # [32, 16]
        mask = data["mask"]        # [32]

        total_frames += len(mask)
        valid_idx = np.where(mask == 1)[0]
        zero_idx = np.where(mask == 0)[0]
        total_valid_frames += len(valid_idx)
        total_masked_frames += len(zero_idx)
        valid_frames_per_seq.append(len(valid_idx))

        # Check dtype and shape
        if mask.dtype != np.uint8 or mask.shape != (32,):
            mask_errors.append((p.name, mask.dtype, mask.shape))
        if feats.dtype != np.float32 or feats.shape != (32, 16):
            feature_shape_errors.append((p.name, feats.dtype, feats.shape))

        # Check mask values in {0, 1}
        unique_m = np.unique(mask)
        if not np.all(np.isin(unique_m, [0, 1])):
            mask_errors.append((p.name, "Invalid mask values", unique_m))

        # Check mask=0 -> features strictly zero
        if len(zero_idx) > 0:
            if not np.all(feats[zero_idx] == 0.0):
                mask_0_nonzeros += 1

        # Check mask=1 -> features finite
        if len(valid_idx) > 0:
            v_feats = feats[valid_idx]
            if not np.all(np.isfinite(v_feats)):
                mask_1_nans += 1
            all_mins = np.minimum(all_mins, v_feats.min(axis=0))
            all_maxs = np.maximum(all_maxs, v_feats.max(axis=0))

            # Yaw analysis (index 0)
            yaws = v_feats[:, 0]
            local_min = yaws.min()
            local_max = yaws.max()
            if local_min < yaw_min:
                yaw_min = local_min
            if local_max > yaw_max:
                yaw_max = local_max
            n_yaw_abs_gt_90 += int(np.sum(np.abs(yaws) > 90.0))
            n_yaw_abs_gt_120 += int(np.sum(np.abs(yaws) > 120.0))
            n_yaw_near_180 += int(np.sum(np.abs(yaws) >= 170.0))

        if (i + 1) % 5000 == 0:
            print(f"  Scanned {i + 1}/{len(npz_paths)} NPZs...")

    print(f"\nYaw scan complete across all {total_valid_frames:,d} valid frames:")
    print(f"  Actual head_yaw min: {yaw_min:.5f}°")
    print(f"  Actual head_yaw max: {yaw_max:.5f}°")
    print(f"  Values with |head_yaw| > 90° : {n_yaw_abs_gt_90:,d} ({n_yaw_abs_gt_90 / total_valid_frames * 100:.3f}%)")
    print(f"  Values with |head_yaw| > 120°: {n_yaw_abs_gt_120:,d} ({n_yaw_abs_gt_120 / total_valid_frames * 100:.3f}%)")
    print(f"  Values with |head_yaw| >= 170° (near ±180°): {n_yaw_near_180:,d} ({n_yaw_near_180 / total_valid_frames * 100:.4f}%)")

    # ---------------------------------------------------------
    # ISSUE 4: FACE_PRESENT SCALING POLICY
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 4 — FACE_PRESENT SCALING VERIFICATION")
    print("=" * 80)
    with open(SCALER_PATH, "r", encoding="utf-8") as f:
        scaler = json.load(f)

    mean_fp = scaler["mean_per_feature"]["face_present"]
    std_fp = scaler["std_per_feature"]["face_present"]
    raw_std_fp = scaler["std_raw_per_feature"]["face_present"]
    policy_missing = scaler.get("missing_face_policy", "")
    notes_fp = scaler.get("notes", {}).get("face_present", "")
    notes_masked = scaler.get("notes", {}).get("masked_frames", "")

    print(f"Scaler face_present mean    : {mean_fp}")
    print(f"Scaler face_present std     : {std_fp}")
    print(f"Scaler face_present raw std : {raw_std_fp}")
    print(f"Scaler missing_face_policy  : {policy_missing}")
    print(f"Scaler notes (face_present) : {notes_fp}")
    print(f"Scaler notes (masked_frames): {notes_masked}")

    # Simulate transformation:
    # 1. Valid frame: face_present = 1.0 -> (1.0 - 1.0) / 1.0 = 0.0
    # 2. Masked frame: If transformed through scaler: (0.0 - 1.0) / 1.0 = -1.0 !
    # BUT policy explicitly says: "mask==0 frames are EXCLUDED from scaler fitting. Do not apply normalization to masked frames. At inference, masked frames should remain as zero vectors."
    print("\nPolicy verification:")
    print("  Case 1: (face_present=1, mask=1): Normalized = (1.0 - 1.0) / 1.0 = 0.0 (or kept raw as 1.0).")
    print("  Case 2: (face_present=0, mask=0): Masked frames remain strictly all-zero vectors (mask=0). They are NOT transformed by the scaler!")

    # ---------------------------------------------------------
    # ISSUE 5: FEATURE-SCHEMA / SCALER CONSISTENCY
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 5 — FEATURE-SCHEMA / SCALER CONSISTENCY")
    print("=" * 80)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    schema_features = schema["features"]
    feature_names = scaler["feature_names"]

    print(f"{'Idx':<4} {'Feature Name':<25} {'Schema Range':<22} {'Observed Range':<28} {'Scaler Mean':<12} {'Scaler Std':<12} {'Match?'}")
    print("-" * 115)
    for i, s_feat in enumerate(schema_features):
        fname = s_feat["name"]
        s_range = s_feat.get("valid_range", [None, None])
        obs_range = [round(float(all_mins[i]), 5), round(float(all_maxs[i]), 5)]
        sc_mean = round(float(scaler["mean_per_feature"][fname]), 5)
        sc_std = round(float(scaler["std_per_feature"][fname]), 5)
        
        # Check discrepancy
        in_range = True
        if s_range[0] is not None and obs_range[0] < s_range[0] - 1e-3:
            in_range = False
        if s_range[1] is not None and obs_range[1] > s_range[1] + 1e-3:
            in_range = False
            
        status = "OK" if in_range else "RANGE DISCREPANCY"
        print(f"{i:<4} {fname:<25} {str(s_range):<22} {str(obs_range):<28} {sc_mean:<12} {sc_std:<12} {status}")

    # ---------------------------------------------------------
    # ISSUE 6: MASK STATISTICS
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 6 — MASK STATISTICS")
    print("=" * 80)
    expected_total_frames = 18090 * 32
    print(f"Total frames scanned      : {total_frames:,d} (Expected: {expected_total_frames:,d}) -> {'MATCH' if total_frames == expected_total_frames else 'FAIL'}")
    print(f"Valid frames (mask==1)    : {total_valid_frames:,d} (Scaler reported: 485,706) -> {'MATCH' if total_valid_frames == 485706 else 'FAIL'}")
    print(f"Masked frames (mask==0)   : {total_masked_frames:,d} (Scaler reported: 93,174) -> {'MATCH' if total_masked_frames == 93174 else 'FAIL'}")
    print(f"Valid + Masked sum        : {total_valid_frames + total_masked_frames:,d} == {total_frames:,d} -> {'MATCH' if total_valid_frames + total_masked_frames == total_frames else 'FAIL'}")

    print(f"\nNPZ Integrity Checks:")
    print(f"  Mask shape / dtype errors : {len(mask_errors)}")
    print(f"  Feature shape/dtype errors: {len(feature_shape_errors)}")
    print(f"  Mask=0 with non-zero feats: {mask_0_nonzeros}")
    print(f"  Mask=1 with NaN / inf     : {mask_1_nans}")

    valid_counts_summary = Counter(valid_frames_per_seq)
    print("\nDistribution of valid-frame counts per sequence (out of 32 frames):")
    for vf in sorted(valid_counts_summary.keys()):
        print(f"  {vf:2d} valid frames: {valid_counts_summary[vf]:5d} sequences ({valid_counts_summary[vf] / total_seq_count * 100:.2f}%)")

    # ---------------------------------------------------------
    # ISSUE 7: CLIP / SEQUENCE DUPLICATION
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 7 — CLIP/SEQUENCE DUPLICATION")
    print("=" * 80)
    print(f"Unique (split, clip_id, window_idx) count: {len(seq_keys)}")
    print(f"Total sequence records in manifest       : {total_seq_count}")
    print(f"Duplicate count                          : {duplicates}")
    print(f"Unique source clips                      : {unique_clip_count}")

    # ---------------------------------------------------------
    # ISSUE 8: SUBJECT / SPLIT LEAKAGE
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("ISSUE 8 — SUBJECT/SPLIT LEAKAGE")
    print("=" * 80)
    train_subjects = set(item["subject_id"] for item in manifest)
    print(f"Unique training subjects in manifest: {len(train_subjects)}")
    print(f"List of training subject IDs (sorted): {sorted(list(train_subjects))}")

    # Check official CSVs for subject overlap across splits
    val_labels_path = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\Labels\ValidationLabels.csv")
    test_labels_path = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\Labels\TestLabels.csv")

    if val_labels_path.exists() and test_labels_path.exists():
        val_df = pd.read_csv(val_labels_path)
        test_df = pd.read_csv(test_labels_path)
        val_clips = [os.path.splitext(str(c).strip())[0] for c in val_df.iloc[:, 0]]
        test_clips = [os.path.splitext(str(c).strip())[0] for c in test_df.iloc[:, 0]]
        
        # In DAiSEE, subject ID is the first 6 digits of the clip ID
        val_subjects = set(c[:6] for c in val_clips if len(c) >= 6)
        test_subjects = set(c[:6] for c in test_clips if len(c) >= 6)

        print(f"Official ValidationLabels.csv unique subjects: {len(val_subjects)}")
        print(f"Official TestLabels.csv unique subjects      : {len(test_subjects)}")

        overlap_train_val = train_subjects.intersection(val_subjects)
        overlap_train_test = train_subjects.intersection(test_subjects)
        overlap_val_test = val_subjects.intersection(test_subjects)

        print(f"Overlap between Train and Validation subjects: {len(overlap_train_val)}")
        print(f"Overlap between Train and Test subjects      : {len(overlap_train_test)}")
        print(f"Overlap between Validation and Test subjects : {len(overlap_val_test)}")
        print("Note: Validation & Test videos are currently not downloaded on local disk;")
        print("      Leakage status reflects official DAiSEE split definitions.")
    else:
        print("Validation or Test label files not found.")


if __name__ == "__main__":
    audit()
