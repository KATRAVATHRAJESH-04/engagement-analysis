"""
scratch/phase9_feature_analysis.py
==================================
Phase 9C: Diagnostic Analysis of the 16 Canonical Visual Features
Analyzes:
  - Per-class feature distributions (mean, std, ranges) on Train and Validation
  - Spearman rank correlation with ordinal engagement labels (0, 1, 2, 3)
  - Feature group importance / sensitivity via zero-masking ablation on the frozen model:
      * Head pose (0, 1, 2)
      * Eye / Gaze / Blink (3, 4, 6, 7, 8, 9)
      * Mouth / Eyebrow (5, 10, 11, 12, 13)
      * Face Position / Quality (14, 15)
  - Temporal dynamics (variance across the 32-frame sequence)
  - Missing-face rate (mask==0)
Outputs:
  - reports/phase9_feature_analysis_data.json
"""

import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.stats as stats
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

PROJECT_ROOT = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
sys.path.insert(0, str(PROJECT_ROOT))

from app.model import load_model_from_checkpoint
from training.datasets.daisee_sequence_dataset import DAiSEESequenceDataset

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "video_temporal_transformer_daisee_v1.pt"
FEATURE_SCHEMA_PATH = PROJECT_ROOT / "configs" / "video_feature_schema.json"
SCALER_PATH = PROJECT_ROOT / "configs" / "video_train_scaler.json"
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_NAMES = [
    "head_yaw", "head_pitch", "head_roll",
    "ear_left", "ear_right", "mar",
    "gaze_x", "gaze_y",
    "blink_left", "blink_right",
    "eyebrow_distance", "eyebrow_raise",
    "mouth_corner_distance", "mouth_stretch",
    "face_size_ratio", "face_quality_score"
]

FEATURE_GROUPS = {
    "head_pose": [0, 1, 2],
    "eye_gaze_blink": [3, 4, 6, 7, 8, 9],
    "mouth_eyebrow": [5, 10, 11, 12, 13],
    "face_geometry_quality": [14, 15],
}


def run_feature_analysis():
    print("=" * 80)
    print("PHASE 9C: FEATURE ANALYSIS & DIAGNOSTICS")
    print("=" * 80)

    device = torch.device("cpu")
    print(f"Loading frozen model from {CHECKPOINT_PATH}...")
    model, _ = load_model_from_checkpoint(str(CHECKPOINT_PATH), device)
    model.eval()

    # Load unnormalized data for direct physical/geometric statistics
    print("\n1. Extracting unnormalized feature sequences from Validation set...")
    val_ds_raw = DAiSEESequenceDataset(split="validation", return_metadata=True, normalize=False)
    val_loader_raw = DataLoader(val_ds_raw, batch_size=128, shuffle=False)

    all_raw_features = []
    all_masks = []
    all_labels = []

    for feats, masks, labels, _ in val_loader_raw:
        all_raw_features.append(feats.numpy())
        all_masks.append(masks.numpy())
        all_labels.extend(labels.numpy().tolist())

    raw_feats_arr = np.concatenate(all_raw_features, axis=0)  # [N, 32, 16]
    masks_arr = np.concatenate(all_masks, axis=0)              # [N, 32]
    labels_arr = np.array(all_labels)                          # [N]
    N, T, F = raw_feats_arr.shape

    print(f"Collected {N} sequences (T={T}, F={F}).")

    # Missing face analysis
    total_frames = N * T
    valid_frames = int(np.sum(masks_arr == 1))
    missing_frames = int(np.sum(masks_arr == 0))
    missing_rate = missing_frames / total_frames
    print(f"  Missing face frames: {missing_frames:,d}/{total_frames:,d} ({missing_rate*100:.3f}%)")

    # Compute valid per-sequence mean features: [N, 16]
    seq_means = []
    seq_stds = []
    for i in range(N):
        valid_idx = np.where(masks_arr[i] == 1)[0]
        if len(valid_idx) > 0:
            seq_means.append(np.mean(raw_feats_arr[i, valid_idx], axis=0))
            seq_stds.append(np.std(raw_feats_arr[i, valid_idx], axis=0))
        else:
            seq_means.append(np.zeros(F, dtype=np.float32))
            seq_stds.append(np.zeros(F, dtype=np.float32))

    seq_means_arr = np.array(seq_means)  # [N, 16]
    seq_stds_arr = np.array(seq_stds)    # [N, 16]

    # Per-class statistics and Spearman rank correlation
    feature_stats = {}
    print("\n2. Computing feature statistics & Spearman correlations with engagement labels:")
    for f_idx, fname in enumerate(FEATURE_NAMES):
        vals = seq_means_arr[:, f_idx]
        corr, pval = stats.spearmanr(vals, labels_arr)

        class_means = {}
        class_stds = {}
        for c in range(4):
            c_mask = (labels_arr == c)
            class_means[c] = round(float(np.mean(vals[c_mask])), 4)
            class_stds[c] = round(float(np.std(vals[c_mask])), 4)

        feature_stats[fname] = {
            "index": f_idx,
            "spearman_correlation": round(float(corr), 4),
            "p_value": float(pval),
            "mean_temporal_std": round(float(np.mean(seq_stds_arr[:, f_idx])), 4),
            "per_class_mean": class_means,
            "per_class_std": class_stds,
        }
        print(f"  {f_idx:2d}. {fname:<22}: Spearman r = {corr:+6.4f} (p={pval:.2e}) | Class means [0,1,2,3]: {[class_means[c] for c in range(4)]}")

    # Feature Group Masking Ablation (Sensitivity Diagnostic)
    print("\n3. Running Feature Group Masking Sensitivity on Validation Split...")
    val_ds_norm = DAiSEESequenceDataset(split="validation", return_metadata=False, normalize=True)
    val_loader_norm = DataLoader(val_ds_norm, batch_size=128, shuffle=False)

    # Baseline performance
    all_preds_base = []
    all_y_true = []
    with torch.no_grad():
        for feats, masks, labels in val_loader_norm:
            feats = feats.to(device)
            masks = masks.to(device)
            logits = model(feats, masks)
            all_preds_base.extend(logits.argmax(dim=-1).cpu().tolist())
            all_y_true.extend(labels.tolist())

    base_y_true = np.array(all_y_true)
    base_acc = float(accuracy_score(base_y_true, all_preds_base))
    _, _, base_f1, _ = precision_recall_fscore_support(base_y_true, all_preds_base, average="macro", zero_division=0)
    print(f"  Baseline (all 16 features): Acc = {base_acc*100:.2f}%, Macro F1 = {base_f1*100:.2f}%")

    ablation_results = {
        "baseline": {"accuracy": round(base_acc, 4), "macro_f1": round(base_f1, 4)}
    }

    for group_name, indices in FEATURE_GROUPS.items():
        all_preds_abl = []
        with torch.no_grad():
            for feats, masks, labels in val_loader_norm:
                feats_abl = feats.clone().to(device)
                # Zero-out the selected features (in normalized space, 0 is the mean)
                feats_abl[:, :, indices] = 0.0
                masks = masks.to(device)
                logits = model(feats_abl, masks)
                all_preds_abl.extend(logits.argmax(dim=-1).cpu().tolist())

        abl_acc = float(accuracy_score(base_y_true, all_preds_abl))
        _, _, abl_f1, _ = precision_recall_fscore_support(base_y_true, all_preds_abl, average="macro", zero_division=0)
        delta_acc = (abl_acc - base_acc) * 100
        delta_f1 = (abl_f1 - base_f1) * 100

        ablation_results[group_name] = {
            "masked_indices": indices,
            "feature_count": len(indices),
            "accuracy": round(abl_acc, 4),
            "macro_f1": round(abl_f1, 4),
            "delta_accuracy_pct": round(delta_acc, 2),
            "delta_macro_f1_pct": round(delta_f1, 2),
        }
        print(f"  Masking {group_name:<22} (idx {str(indices):<18}): Acc = {abl_acc*100:5.2f}% ({delta_acc:+5.2f}%) | Macro F1 = {abl_f1*100:5.2f}% ({delta_f1:+5.2f}%)")

    # Save JSON report
    output_data = {
        "missing_face_statistics": {
            "total_frames": total_frames,
            "valid_frames": valid_frames,
            "missing_frames": missing_frames,
            "missing_rate_pct": round(missing_rate * 100, 4),
        },
        "feature_statistics": feature_stats,
        "feature_group_ablation": ablation_results,
        "scientific_disclosure": (
            "These features represent geometric, spatial, and kinematic visual proxies "
            "(head pose from solvePnP, eye openness via EAR, mouth openness via MAR, approximate gaze vectors). "
            "They measure overt behavioral cues and should not be construed as causal internal cognitive or emotional ground truth."
        )
    }

    out_json = REPORTS_DIR / "phase9_feature_analysis_data.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nFeature analysis data written to: {out_json}")
    return output_data


if __name__ == "__main__":
    run_feature_analysis()
