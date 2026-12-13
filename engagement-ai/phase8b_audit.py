"""
phase8b_audit.py
Phase 8B: Comprehensive structural audit of Validation and Test canonical NPZ sequences.
"""
import io
import json
import hashlib
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

# Windows CP1252 stdout fix
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

# Paths
ENGAGEMENT_ROOT = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
LABELS_DIR      = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\Labels")
OUT_BASE        = ENGAGEMENT_ROOT / "data" / "processed" / "daisee_sequences"
SCALER_PATH     = ENGAGEMENT_ROOT / "configs" / "video_train_scaler.json"
CHECKPOINT      = ENGAGEMENT_ROOT / "checkpoints" / "video_temporal_transformer_daisee_v1.pt"
TRAIN_NPZ_DIR   = OUT_BASE / "train"

# Canonical contract
SEQ_LEN  = 32
FEAT_DIM = 16

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def to_str(val):
    item = val.item() if hasattr(val, "item") else val
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    return str(item)

def norm_clip(v):
    s = str(v).strip()
    for ext in (".avi", ".mp4", ".mkv"):
        if s.lower().endswith(ext):
            s = s[:-len(ext)]
    return s

def run_audit():
    print("=" * 80)
    print("PHASE 8B: COMPREHENSIVE STRUCTURAL AUDIT (VALIDATION & TEST)")
    print("=" * 80)

    # 1. Load official labels
    print("\n[Step 1] Loading official labels...")
    df_train = pd.read_csv(LABELS_DIR / "TrainLabels.csv")
    df_val   = pd.read_csv(LABELS_DIR / "ValidationLabels.csv")
    df_test  = pd.read_csv(LABELS_DIR / "TestLabels.csv")

    for df in [df_train, df_val, df_test]:
        df.columns = [c.strip() for c in df.columns]
        df["clip_id"] = df["ClipID"].map(norm_clip)

    official_train = dict(zip(df_train["clip_id"], df_train["Engagement"].astype(int)))
    official_val   = dict(zip(df_val["clip_id"],   df_val["Engagement"].astype(int)))
    official_test  = dict(zip(df_test["clip_id"],  df_test["Engagement"].astype(int)))

    print(f"  Official Train clips     : {len(official_train)}")
    print(f"  Official Validation clips: {len(official_val)}")
    print(f"  Official Test clips      : {len(official_test)}")

    global_subject_to_splits = defaultdict(set)
    # Register train subjects from official labels
    for cid in official_train:
        global_subject_to_splits[cid[:6]].add("train")

    results = {}

    for split, official_labels in [("validation", official_val), ("test", official_test)]:
        print(f"\n{'='*70}")
        print(f"AUDITING SPLIT: {split.upper()}")
        print(f"{'='*70}")
        t0 = time.time()

        out_dir  = OUT_BASE / split
        npz_list = sorted(out_dir.glob("*.npz"))

        n_official = len(official_labels)
        clip_to_seqs = defaultdict(list)
        for p in npz_list:
            clip_id = p.stem.rsplit("_seq", 1)[0]
            clip_to_seqs[clip_id].append(p)

        n_processed   = len(clip_to_seqs)
        missing_clips = [c for c in official_labels if c not in clip_to_seqs]
        n_missing     = len(missing_clips)
        n_total_seqs  = len(npz_list)

        seqs_per_clip = {c: len(seqs) for c, seqs in clip_to_seqs.items()}
        seq_counts    = list(seqs_per_clip.values())
        count_dist    = Counter(seq_counts)

        label_dist        = Counter()
        label_mismatches  = []
        dup_keys          = Counter()
        split_tag_errors  = []
        shape_errors      = []
        dtype_errors      = []
        mask_errors       = []
        zero_feat_errors  = []
        finite_errors     = []
        nan_count         = 0
        inf_count         = 0
        corrupt_files     = []
        chrono_errors     = []
        split_subjects    = set()

        print(f"  Source videos expected   : {n_official}")
        print(f"  Clips processed          : {n_processed} (missing={n_missing})")
        print(f"  Total sequence files     : {n_total_seqs}")
        print(f"  Sequences per clip dist  : {dict(sorted(count_dist.items()))}")
        print(f"  Min / Max seqs per clip  : {min(seq_counts) if seq_counts else 0} / {max(seq_counts) if seq_counts else 0}")
        print(f"  Verifying {n_total_seqs} NPZ files in detail...")

        for i, p in enumerate(npz_list):
            try:
                data = np.load(str(p), allow_pickle=False)
            except Exception as e:
                corrupt_files.append((p.name, str(e)))
                continue

            feat      = data["features"]
            mask      = data["mask"]
            label     = int(data["label"])
            clip_id   = to_str(data["clip_id"])
            subject   = to_str(data["subject_id"])
            split_tag = to_str(data["split"])
            win_idx   = int(data["window_idx"])

            label_dist[label] += 1
            split_subjects.add(subject)
            global_subject_to_splits[subject].add(split_tag)

            # Split tag verification
            if split_tag != split:
                split_tag_errors.append((p.name, split_tag))

            # Duplicate key check: (split, clip_id, window_idx)
            dup_keys[(split_tag, clip_id, win_idx)] += 1

            # Label verification against official CSV
            if clip_id in official_labels:
                if label != official_labels[clip_id]:
                    label_mismatches.append((clip_id, win_idx, label, official_labels[clip_id]))
            else:
                label_mismatches.append((clip_id, win_idx, label, "NOT_IN_CSV"))

            # Feature shape and dtype
            if feat.shape != (SEQ_LEN, FEAT_DIM):
                shape_errors.append((p.name, feat.shape))
            if feat.dtype != np.float32:
                dtype_errors.append((p.name, str(feat.dtype)))

            # Mask shape and dtype
            if mask.shape != (SEQ_LEN,):
                mask_errors.append((p.name, "shape", mask.shape))
            if mask.dtype != np.uint8:
                mask_errors.append((p.name, "dtype", str(mask.dtype)))

            # Mask values must be {0, 1}
            bad_mask_vals = np.unique(mask[~np.isin(mask, [0, 1])])
            if len(bad_mask_vals) > 0:
                mask_errors.append((p.name, "bad_values", bad_mask_vals.tolist()))

            # Contract: mask == 0 must have exactly zero feature vector
            zero_mask_idx = np.where(mask == 0)[0]
            for t in zero_mask_idx:
                if not np.all(feat[t] == 0.0):
                    zero_feat_errors.append((p.name, int(t), feat[t].tolist()))
                    break

            # Contract: mask == 1 must have finite feature values
            valid_mask_idx = np.where(mask == 1)[0]
            for t in valid_mask_idx:
                if not np.all(np.isfinite(feat[t])):
                    finite_errors.append((p.name, int(t)))
                    break

            # NaN / Inf checks
            nan_count += int(np.sum(np.isnan(feat)))
            inf_count += int(np.sum(np.isinf(feat)))

            if (i + 1) % 2000 == 0 or (i + 1) == n_total_seqs:
                print(f"    ... verified {i+1}/{n_total_seqs} NPZs")

        # Chronological window sequence check
        chrono_ok = True
        for cid, seqs in clip_to_seqs.items():
            idxs = sorted(int(f.stem.rsplit("_seq", 1)[1]) for f in seqs)
            if idxs != list(range(len(idxs))):
                chrono_errors.append((cid, idxs))
                chrono_ok = False

        dupes = {k: v for k, v in dup_keys.items() if v > 1}

        print(f"\n  --- {split.upper()} Audit Results ---")
        print(f"  [1] Official clips               : {n_official}")
        print(f"  [2] Processed clips              : {n_processed}")
        print(f"  [3] Missing clips                : {n_missing}")
        print(f"  [4] Total sequence files         : {n_total_seqs}")
        print(f"  [5] Unique subjects              : {len(split_subjects)}")
        print(f"  [6] Label distribution           : {dict(sorted(label_dist.items()))}")
        print(f"  [7] Label mismatches vs CSV      : {len(label_mismatches)}")
        print(f"  [8] Duplicate keys               : {len(dupes)}")
        print(f"  [9] Split tag errors             : {len(split_tag_errors)}")
        print(f"  [10] Feature shape errors (32,16): {len(shape_errors)}")
        print(f"  [11] Feature dtype errors (f32)  : {len(dtype_errors)}")
        print(f"  [12] Mask shape/dtype errors     : {len(mask_errors)}")
        print(f"  [13] mask=0 non-zero feat errors : {len(zero_feat_errors)}")
        print(f"  [14] mask=1 non-finite errors    : {len(finite_errors)}")
        print(f"  [15] Total NaNs detected         : {nan_count}")
        print(f"  [16] Total Infs detected         : {inf_count}")
        print(f"  [17] Chronological ordering      : {'PASS' if chrono_ok else 'FAIL'}")
        print(f"  [18] Corrupt / unreadable files  : {len(corrupt_files)}")
        print(f"  Audit time for {split:<10}      : {time.time() - t0:.2f}s")

        split_pass = (
            n_missing == 0
            and len(label_mismatches) == 0
            and len(dupes) == 0
            and len(split_tag_errors) == 0
            and len(shape_errors) == 0
            and len(dtype_errors) == 0
            and len(mask_errors) == 0
            and len(zero_feat_errors) == 0
            and len(finite_errors) == 0
            and nan_count == 0
            and inf_count == 0
            and chrono_ok
            and len(corrupt_files) == 0
        )

        results[split] = {
            "official_clips": n_official,
            "processed_clips": n_processed,
            "missing_clips": n_missing,
            "total_sequences": n_total_seqs,
            "unique_subjects": len(split_subjects),
            "subjects_list": sorted(list(split_subjects)),
            "sequences_per_clip_dist": dict(sorted(count_dist.items())),
            "label_distribution": dict(sorted(label_dist.items())),
            "label_mismatches": len(label_mismatches),
            "duplicate_keys": len(dupes),
            "split_tag_errors": len(split_tag_errors),
            "shape_errors": len(shape_errors),
            "dtype_errors": len(dtype_errors),
            "mask_errors": len(mask_errors),
            "zero_feat_errors": len(zero_feat_errors),
            "finite_errors": len(finite_errors),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "chrono_ok": chrono_ok,
            "corrupt_files": len(corrupt_files),
            "PASS": split_pass,
        }

    # Cross-split participant leakage check
    print(f"\n{'='*70}")
    print("CROSS-SPLIT PARTICIPANT LEAKAGE CHECK")
    print(f"{'='*70}")
    leakage = {s: splits for s, splits in global_subject_to_splits.items() if len(splits) > 1}
    print(f"  Total unique subjects tracked: {len(global_subject_to_splits)}")
    print(f"  Subjects in multiple splits  : {len(leakage)}")
    if leakage:
        print(f"  !! LEAKAGE DETECTED: {leakage}")
    else:
        print("  PASS: Zero participant overlap across Train, Validation, and Test.")

    results["cross_split_leakage"] = {
        "total_unique_subjects": len(global_subject_to_splits),
        "leaked_subjects_count": len(leakage),
        "leaked_subjects": {s: list(sp) for s, sp in leakage.items()},
        "PASS": len(leakage) == 0,
    }

    # Protection audit
    print(f"\n{'='*70}")
    print("PROTECTION & CHECKSUM VERIFICATION")
    print(f"{'='*70}")
    BASELINE = {
        "TrainLabels.csv":       "e7f83a3f8f2ebb8f362cfd580238a17b830391bb16ca4bc188e1d9c796bef9ad",
        "ValidationLabels.csv":  "fa229b1459ac7351e69d811abf9bb1a51d38ff7392bee190f8ebef44e88ca36c",
        "TestLabels.csv":        "300789feb364ad0fe78d34736c903302166e64e4af3e4f9127de2479a7b2d7ce",
        "checkpoint":            "2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9",
        "scaler":                "66e282b8708444130f9f9eafc37df7b3e9267fecd7cc08d4103741edc3ad9f1f",
    }
    current = {
        "TrainLabels.csv":      sha256(LABELS_DIR / "TrainLabels.csv"),
        "ValidationLabels.csv": sha256(LABELS_DIR / "ValidationLabels.csv"),
        "TestLabels.csv":       sha256(LABELS_DIR / "TestLabels.csv"),
        "checkpoint":           sha256(CHECKPOINT),
        "scaler":               sha256(SCALER_PATH),
    }
    prot_pass = True
    checksum_results = {}
    for k, base in BASELINE.items():
        match = (base == current[k])
        if not match:
            prot_pass = False
        checksum_results[k] = {"expected": base, "actual": current[k], "match": match}
        print(f"  {k:<25}: {'PASS' if match else 'FAIL'}")

    train_npz_count = len(list(TRAIN_NPZ_DIR.glob("*.npz"))) if TRAIN_NPZ_DIR.exists() else 0
    train_npz_ok    = (train_npz_count == 18090)
    print(f"  Train NPZ count          : {train_npz_count} (expected: 18,090) -> {'PASS' if train_npz_ok else 'FAIL'}")

    results["protection"] = {
        "checksums": checksum_results,
        "checksums_pass": prot_pass,
        "train_npz_count": train_npz_count,
        "train_npz_pass": train_npz_ok,
        "PASS": prot_pass and train_npz_ok,
    }

    # Final verdict
    overall_pass = (
        results["validation"]["PASS"]
        and results["test"]["PASS"]
        and results["cross_split_leakage"]["PASS"]
        and results["protection"]["PASS"]
    )

    print(f"\n{'='*80}")
    print("PHASE 8B FINAL VERDICT")
    print(f"{'='*80}")
    print(f"  Validation Split Audit    : {'PASS' if results['validation']['PASS'] else 'FAIL'}")
    print(f"  Test Split Audit          : {'PASS' if results['test']['PASS'] else 'FAIL'}")
    print(f"  Cross-Split Leakage Check : {'PASS' if results['cross_split_leakage']['PASS'] else 'FAIL'}")
    print(f"  Protection & Checksums    : {'PASS' if results['protection']['PASS'] else 'FAIL'}")
    print(f"\n>>> OVERALL PHASE 8B STATUS: {'PASS' if overall_pass else 'FAIL'} <<<\n")

    # Save JSON report
    reports_dir = ENGAGEMENT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "phase8b_audit_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Audit JSON report written to: {json_path}")

    return overall_pass

if __name__ == "__main__":
    success = run_audit()
    sys.exit(0 if success else 1)
