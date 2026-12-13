# ==============================================================================
# LEGACY / DEPRECATED — Multi-modal Normalization and Split Script
# ==============================================================================
# Generates normalized train/val/test splits for the OLD multimodal pipeline
# (DAiSEE 136-dim + AMI). Not compatible with the new [32,F] sequence format.
#
# Status      : DEPRECATED
# Replacement : Normalization will be done inline in the new training pipeline
#               after all sequences are validated.
# Safe to delete after the video-only pipeline is validated end-to-end.
# ==============================================================================
"""
normalize_and_split.py
======================
Post-preprocessing normalization and train/val/test split generation.

For DAiSEE:
  - Splits are already official (train/validation/test) from the label CSVs.
  - Compute training set statistics (mean, std per feature dim).
  - Apply z-score normalization using ONLY training stats.
  - Write normalized npz files alongside originals (or in-place with backup).
  - Write scaler.json for inference-time use.

For AMI:
  - Split windows chronologically: first 70% = train, next 15% = val, last 15% = test.
  - Apply same normalization approach.
  - Append split info to ami_manifest.json.

Outputs:
  engagement-ai/scalers/daisee_scaler.json   (mean, std per dim)
  engagement-ai/scalers/ami_scaler.json
  engagement-ai/splits/daisee_manifest.json  (updated with normalized_npz paths)
  engagement-ai/splits/ami_manifest.json     (updated with split + normalized_npz)

Usage:
  python preprocessing/normalize_and_split.py
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
SPLITS_DIR  = BASE / "splits"
SCALERS_DIR = BASE / "scalers"
DATA_DIR    = BASE / "data" / "processed"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


# -------------------------------------------------
# Helpers
# -------------------------------------------------

def load_manifest(path: Path) -> List[dict]:
    with open(path) as f:
        return json.load(f)


def save_manifest(manifest: List[dict], path: Path):
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"Saved manifest: {path} ({len(manifest)} entries)")


def compute_train_stats(manifest: List[dict], split_key: str = "split",
                        train_val: str = "train") -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-dim mean and std from training set entries."""
    train_entries = [e for e in manifest
                     if e.get(split_key) == train_val and e.get("status") in ("ok", "cached")]
    log.info(f"Computing stats from {len(train_entries)} training samples...")

    all_feats = []
    for entry in tqdm(train_entries, desc="Loading train feats", unit="clip"):
        npz_path = entry.get("npz") or entry.get("normalized_npz")
        if not npz_path or not Path(npz_path).exists():
            continue
        data = np.load(npz_path)
        all_feats.append(data["features"].astype(np.float32))

    if not all_feats:
        raise ValueError("No training samples found!")

    stacked = np.stack(all_feats)  # (N, D)
    mean = stacked.mean(axis=0)
    std  = stacked.std(axis=0)
    std  = np.where(std < 1e-8, 1.0, std)  # avoid div-by-zero for constant dims

    log.info(f"Feature dims: {stacked.shape[1]}, N_train: {stacked.shape[0]}")
    log.info(f"Mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    log.info(f"Std  range: [{std.min():.4f}, {std.max():.4f}]")
    return mean, std


def normalize_and_save(manifest: List[dict], mean: np.ndarray, std: np.ndarray,
                        out_subdir: str, split_key: str = "split") -> List[dict]:
    """
    Apply z-score normalization to all entries in manifest.
    Saves normalized features to new .npz files in <out_subdir> subdirectory.
    Returns updated manifest.
    """
    norm_dir = DATA_DIR / out_subdir / "normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)

    updated = []
    for entry in tqdm(manifest, desc="Normalizing", unit="clip"):
        npz_path = entry.get("npz")
        if not npz_path or not Path(npz_path).exists():
            entry["normalized_npz"] = None
            updated.append(entry)
            continue

        data = np.load(npz_path)
        feats = data["features"].astype(np.float32)
        label = data["label"]

        norm_feats = (feats - mean) / std

        # Build output path preserving original filename
        orig_stem = Path(npz_path).stem
        out_path  = norm_dir / f"{orig_stem}.npz"

        save_dict = {"features": norm_feats, "label": label,
                     "raw_features": feats,
                     "mean": mean.astype(np.float32),
                     "std":  std.astype(np.float32)}

        # Also preserve audio/video sub-features if present
        for k in ("video_features", "audio_features", "speaking_ratio"):
            if k in data:
                save_dict[k] = data[k]

        np.savez_compressed(str(out_path), **save_dict)

        entry["normalized_npz"] = str(out_path)
        updated.append(entry)

    return updated


def save_scaler(mean: np.ndarray, std: np.ndarray, path: Path, metadata: dict = None):
    SCALERS_DIR.mkdir(parents=True, exist_ok=True)
    scaler = {
        "mean":  mean.tolist(),
        "std":   std.tolist(),
        "n_features": len(mean),
        **(metadata or {})
    }
    with open(path, "w") as f:
        json.dump(scaler, f, indent=2)
    log.info(f"Scaler saved: {path}")


# -------------------------------------------------
# AMI split assignment (chronological 70/15/15)
# -------------------------------------------------

def assign_ami_splits(manifest: List[dict]) -> List[dict]:
    """
    Chronologically assign train/val/test to AMI windows.
    Each participant gets the same split boundaries (by time fraction).
    """
    # Get unique windows per participant
    by_participant = defaultdict(list)
    for entry in manifest:
        by_participant[entry["participant"]].append(entry)

    # Sort by window index within each participant
    for p in by_participant:
        by_participant[p].sort(key=lambda x: x["window_idx"])

    # Assign splits per participant based on fractional position
    updated = []
    for p, entries in by_participant.items():
        n = len(entries)
        train_end = int(n * 0.70)
        val_end   = int(n * 0.85)
        for i, entry in enumerate(entries):
            if i < train_end:
                entry["split"] = "train"
            elif i < val_end:
                entry["split"] = "validation"
            else:
                entry["split"] = "test"
            updated.append(entry)

    return updated


# -------------------------------------------------
# Main
# -------------------------------------------------

def process_daisee():
    log.info("=" * 60)
    log.info("NORMALIZING DAiSEE")
    log.info("=" * 60)

    manifest_path = SPLITS_DIR / "daisee_manifest.json"
    if not manifest_path.exists():
        log.error(f"DAiSEE manifest not found: {manifest_path}")
        log.error("Run preprocess_daisee.py first!")
        return

    manifest = load_manifest(manifest_path)
    ok_entries = [e for e in manifest if e.get("status") in ("ok", "cached")]
    log.info(f"Total valid entries: {len(ok_entries)}")

    if len(ok_entries) == 0:
        log.warning("No processed entries found. Run preprocess_daisee.py first!")
        return

    # Check if validation/test splits have entries. If not, apply participant-disjoint split (70/15/15)
    val_raw = [e for e in manifest if e.get("split") == "validation" and e.get("status") in ("ok", "cached")]
    test_raw = [e for e in manifest if e.get("split") == "test" and e.get("status") in ("ok", "cached")]
    if len(val_raw) == 0 and len(test_raw) == 0:
        log.info("Validation/test clips not present in local download. Creating participant-disjoint split (70/15/15)...")
        by_p = defaultdict(list)
        for e in ok_entries:
            p_id = e["clip_id"][:6]
            by_p[p_id].append(e)

        sorted_p = sorted(by_p.keys())
        n_p = len(sorted_p)
        n_train_p = int(round(n_p * 0.70))
        n_val_p = int(round(n_p * 0.15))

        train_p = set(sorted_p[:n_train_p])
        val_p   = set(sorted_p[n_train_p:n_train_p + n_val_p])
        test_p  = set(sorted_p[n_train_p + n_val_p:])

        p_to_split = {}
        for p in train_p: p_to_split[p] = "train"
        for p in val_p: p_to_split[p] = "validation"
        for p in test_p: p_to_split[p] = "test"

        for e in manifest:
            p_id = e["clip_id"][:6]
            if p_id in p_to_split:
                e["split"] = p_to_split[p_id]

        log.info(f"Split participants: {len(train_p)} train, {len(val_p)} validation, {len(test_p)} test")

    # Compute training stats (train-only)
    mean, std = compute_train_stats(manifest, split_key="split", train_val="train")

    # Normalize all splits using train stats
    manifest = normalize_and_save(manifest, mean, std, out_subdir="daisee")

    # Save scaler
    train_entries = [e for e in manifest if e.get("split") == "train" and e.get("status") in ("ok","cached")]
    val_entries   = [e for e in manifest if e.get("split") == "validation" and e.get("status") in ("ok","cached")]
    test_entries  = [e for e in manifest if e.get("split") == "test" and e.get("status") in ("ok","cached")]
    save_scaler(mean, std, SCALERS_DIR / "daisee_scaler.json", metadata={
        "dataset": "DAiSEE",
        "feature_dim": int(len(mean)),
        "n_train": len(train_entries),
        "n_val": len(val_entries),
        "n_test": len(test_entries),
    })

    save_manifest(manifest, manifest_path)

    from collections import Counter
    for split in ["train", "validation", "test"]:
        entries = [e for e in manifest if e.get("split") == split and e.get("status") in ("ok","cached")]
        label_dist = dict(sorted(Counter(e["label"] for e in entries).items()))
        log.info(f"  [{split}] {len(entries)} clips | labels: {label_dist}")


def process_ami():
    log.info("=" * 60)
    log.info("NORMALIZING AMI")
    log.info("=" * 60)

    manifest_path = SPLITS_DIR / "ami_manifest.json"
    if not manifest_path.exists():
        log.error(f"AMI manifest not found: {manifest_path}")
        log.error("Run preprocess_ami.py first!")
        return

    manifest = load_manifest(manifest_path)
    ok_entries = [e for e in manifest if e.get("status") in ("ok", "cached")]
    log.info(f"Total valid entries: {len(ok_entries)}")

    if len(ok_entries) == 0:
        log.warning("No processed AMI entries found. Run preprocess_ami.py first!")
        return

    # Assign chronological splits
    manifest = assign_ami_splits(manifest)

    # Compute training stats (train-only)
    mean, std = compute_train_stats(manifest, split_key="split", train_val="train")

    # Normalize all splits
    manifest = normalize_and_save(manifest, mean, std, out_subdir="ami")

    # Save scaler
    train_entries = [e for e in manifest if e.get("split") == "train" and e.get("status") in ("ok","cached")]
    val_entries   = [e for e in manifest if e.get("split") == "validation" and e.get("status") in ("ok","cached")]
    test_entries  = [e for e in manifest if e.get("split") == "test" and e.get("status") in ("ok","cached")]
    save_scaler(mean, std, SCALERS_DIR / "ami_scaler.json", metadata={
        "dataset": "AMI",
        "session": "ES2002a",
        "feature_dim": int(len(mean)),
        "n_train": len(train_entries),
        "n_val": len(val_entries),
        "n_test": len(test_entries),
    })

    save_manifest(manifest, manifest_path)

    from collections import Counter
    for split in ["train", "validation", "test"]:
        entries = [e for e in manifest if e.get("split") == split and e.get("status") in ("ok","cached")]
        label_dist = dict(sorted(Counter(e["label"] for e in entries).items()))
        log.info(f"  [{split}] {len(entries)} windows | labels: {label_dist}")


def main():
    process_daisee()
    process_ami()
    log.info("\nNormalization complete.")


if __name__ == "__main__":
    main()

