"""
train_video_transformer.py
==========================
Phase 4G: Training Script for Video Temporal Transformer on DAiSEE

Features:
  - Feature dim: F = 16
  - Sequence length: T = 32
  - Target FPS: 8 (~4s window)
  - Input: [B, 32, 16], mask: [B, 32]
  - Labels: {0: 'Very Low', 1: 'Low', 2: 'High', 3: 'Very High'}
  - Scaler: configs/video_train_scaler.json
  - Loss: Class-weighted CrossEntropyLoss (calculated strictly from train split)
  - Split: Stratified clip-level development holdout (90/10)
  - Checkpoint: checkpoints/video_temporal_transformer_daisee_v1.pt
  - Metrics: loss, accuracy, balanced accuracy, macro/weighted F1, precision, recall,
             per-class metrics, confusion matrix, prediction distribution.
  - Post-training checkpoint reload verification.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

# Windows stdout fix
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.video_temporal_transformer import VideoTemporalTransformer
from training.datasets.daisee_sequence_dataset import (
    DAiSEESequenceDataset,
    create_clip_level_dev_split,
)

# Canonical Paths
CONFIGS_DIR = PROJECT_ROOT / "configs"
MANIFEST_PATH = PROJECT_ROOT / "splits" / "daisee_sequences_manifest.json"
SCALER_PATH = CONFIGS_DIR / "video_train_scaler.json"
MODEL_CONFIG_PATH = CONFIGS_DIR / "video_model_config.json"
FEATURE_SCHEMA_PATH = CONFIGS_DIR / "video_feature_schema.json"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_NAME = "video_temporal_transformer_daisee_v1.pt"
REPORTS_DIR = PROJECT_ROOT / "reports"

CLASS_NAMES = ["Very Low", "Low", "High", "Very High"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train Video Temporal Transformer on DAiSEE")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size per step")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    parser.add_argument("--dev-ratio", type=float, default=0.1, help="Ratio of source clips for dev holdout")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--checkpoint-dir", type=str, default=str(CHECKPOINTS_DIR), help="Output checkpoint directory")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weighting in loss")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('cuda', 'cpu', or 'auto')")
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    """Evaluates model and computes all required macro, weighted, per-class metrics and confusion matrix."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_logits: List[np.ndarray] = []

    with torch.no_grad():
        for features, mask, labels in loader:
            features = features.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            logits = model(features, mask)
            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)
            preds = logits.argmax(dim=-1).cpu().numpy()
            targets = labels.cpu().numpy()

            all_preds.extend(preds.tolist())
            all_targets.extend(targets.tolist())
            all_logits.append(logits.cpu().numpy())
            total_samples += len(labels)

    avg_loss = total_loss / max(total_samples, 1)
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # Standard metrics
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class metrics
    p_per_class = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    r_per_class = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2, 3], zero_division=0)

    # Confusion matrix: rows = true, columns = pred
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    # Prediction distribution
    pred_dist = {c: int(np.sum(y_pred == c)) for c in range(4)}
    true_dist = {c: int(np.sum(y_true == c)) for c in range(4)}

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_precision": {CLASS_NAMES[c]: float(p_per_class[c]) for c in range(4)},
        "per_class_recall": {CLASS_NAMES[c]: float(r_per_class[c]) for c in range(4)},
        "per_class_f1": {CLASS_NAMES[c]: float(f1_per_class[c]) for c in range(4)},
        "confusion_matrix": cm.tolist(),
        "prediction_distribution": {CLASS_NAMES[c]: pred_dist[c] for c in range(4)},
        "true_distribution": {CLASS_NAMES[c]: true_dist[c] for c in range(4)},
        "all_preds": all_preds,
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 80)
    print("YOOMX VIDEO TEMPORAL TRANSFORMER TRAINING PIPELINE")
    print("=" * 80)
    print(f"Device               : {device}")
    print(f"Random Seed          : {args.seed}")
    print(f"Epochs               : {args.epochs}")
    print(f"Batch Size           : {args.batch_size}")
    print(f"Learning Rate        : {args.lr}")
    print(f"Weight Decay         : {args.weight_decay}")
    print(f"Early Stopping       : {args.patience} epochs")
    print(f"Development Ratio    : {args.dev_ratio * 100:.1f}% of source clips")

    # Explicit data availability statement
    print("\n[DATA AVAILABILITY STATUS]")
    print("  Official Train videos available : 3,618 / 5,358 labeled clips -> 18,090 sequences")
    print("  Official Train videos missing   : 1,740 clips")
    print("  Official Val videos available   : 0 / 1,429 clips (not available on local disk)")
    print("  Official Test videos available  : 0 / 1,784 clips (not available on local disk)")
    print("  Development evaluation split    : 'dev_train_holdout' (10% stratified source clips).")
    print("  Strict clip-level partitioning  : All 5 windows per clip stay together.")

    # 1. Create clip-level train/dev split
    print("\n1. Partitioning source clips into Train and Development Holdout...")
    train_clips, dev_clips = create_clip_level_dev_split(
        manifest_path=MANIFEST_PATH,
        dev_ratio=args.dev_ratio,
        random_seed=args.seed,
    )
    n_train_clips = len(train_clips)
    n_dev_clips = len(dev_clips)
    n_train_seqs = n_train_clips * 5
    n_dev_seqs = n_dev_clips * 5
    print(f"   Training source clips        : {n_train_clips:,d} ({n_train_seqs:,d} sequences)")
    print(f"   Development holdout clips    : {n_dev_clips:,d} ({n_dev_seqs:,d} sequences)")

    # 2. Build Datasets with in-memory caching for speed
    print("\n2. Loading canonical sequence datasets (caching in RAM for fast iterations)...")
    t_data_0 = time.time()
    train_dataset = DAiSEESequenceDataset(
        manifest_path=MANIFEST_PATH,
        scaler_path=SCALER_PATH,
        split="train",
        clip_ids=train_clips,
        normalize=True,
        cache_in_memory=True,
    )
    dev_dataset = DAiSEESequenceDataset(
        manifest_path=MANIFEST_PATH,
        scaler_path=SCALER_PATH,
        split="train",
        clip_ids=dev_clips,
        normalize=True,
        cache_in_memory=True,
    )
    print(f"   Datasets loaded and cached in {time.time() - t_data_0:.1f}s.")
    print(f"   Train dataset size : {len(train_dataset):,d} sequences")
    print(f"   Dev dataset size   : {len(dev_dataset):,d} sequences")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Calculate Class Weights EXCLUSIVELY from training subset
    train_labels = [entry["label"] for entry in train_dataset.entries]
    train_label_counts = {c: train_labels.count(c) for c in range(4)}
    n_train_total = len(train_labels)

    print(f"\n3. Class Imbalance Handling (Train split labels: {train_label_counts}):")
    if not args.no_class_weights:
        # Balanced weights formula: N / (4 * N_c)
        weights = [n_train_total / (4.0 * max(train_label_counts[c], 1)) for c in range(4)]
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
        print("   Using class-weighted CrossEntropyLoss:")
        for c in range(4):
            print(f"     Class {c} ({CLASS_NAMES[c]:<10}): weight = {weights[c]:.5f} (count = {train_label_counts[c]})")
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    else:
        print("   Using unweighted CrossEntropyLoss.")
        weights = [1.0, 1.0, 1.0, 1.0]
        criterion = nn.CrossEntropyLoss()

    # 4. Instantiate Model
    print("\n4. Instantiating VideoTemporalTransformer:")
    model = VideoTemporalTransformer(
        feature_dim=16,
        d_model=128,
        num_heads=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        num_classes=4,
        max_seq_len=32,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters     : {total_params:,d}")
    print(f"   Trainable parameters : {total_params:,d}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = ckpt_dir / CHECKPOINT_NAME

    best_dev_metric = -1.0  # optimize for macro F1 on development holdout
    best_epoch = -1
    patience_counter = 0

    train_loss_curve: List[float] = []
    dev_loss_curve: List[float] = []
    dev_f1_curve: List[float] = []

    print("\n" + "=" * 80)
    print("STARTING TRAINING LOOP")
    print("=" * 80)

    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t_epoch_0 = time.time()
        model.train()
        running_train_loss = 0.0
        train_samples = 0

        for features, mask, labels in train_loader:
            features = features.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(features, mask)
            loss = criterion(logits, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_train_loss += loss.item() * len(labels)
            train_samples += len(labels)

        scheduler.step()
        epoch_time = time.time() - t_epoch_0
        avg_train_loss = running_train_loss / max(train_samples, 1)
        train_loss_curve.append(avg_train_loss)

        # Evaluate on development holdout
        dev_metrics = evaluate_dataset(model, dev_loader, criterion, device)
        dev_loss = dev_metrics["loss"]
        dev_acc = dev_metrics["accuracy"]
        dev_macro_f1 = dev_metrics["macro_f1"]
        dev_loss_curve.append(dev_loss)
        dev_f1_curve.append(dev_macro_f1)

        print(
            f"Epoch {epoch:2d}/{args.epochs:2d} ({epoch_time:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Dev Loss: {dev_loss:.4f} | Acc: {dev_acc * 100:.2f}% | "
            f"Macro F1: {dev_macro_f1:.4f} | "
            f"Class Recall: [{dev_metrics['per_class_recall']['Very Low']*100:.1f}%, "
            f"{dev_metrics['per_class_recall']['Low']*100:.1f}%, "
            f"{dev_metrics['per_class_recall']['High']*100:.1f}%, "
            f"{dev_metrics['per_class_recall']['Very High']*100:.1f}%]"
        )

        # Save checkpoint if Macro F1 improves
        if dev_macro_f1 > best_dev_metric:
            best_dev_metric = dev_macro_f1
            best_epoch = epoch
            patience_counter = 0

            # Save versioned checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_dev_macro_f1": best_dev_metric,
                    "dev_metrics": dev_metrics,
                    "hyperparameters": {
                        "feature_dim": 16,
                        "d_model": 128,
                        "num_heads": 4,
                        "num_layers": 3,
                        "dim_feedforward": 256,
                        "dropout": 0.1,
                        "num_classes": 4,
                        "max_seq_len": 32,
                        "class_weights": weights,
                        "seed": args.seed,
                    },
                    "versions": {
                        "schema_version": "2.0",
                        "scaler_version": "1.0",
                        "model_version": "1.0",
                    },
                    "data_disclosure": {
                        "split_type": "dev_train_holdout (10% source clips)",
                        "official_validation_used": False,
                        "official_test_used": False,
                    },
                },
                best_checkpoint_path,
            )
            print(f"  -> Best model saved to: {best_checkpoint_path} (Macro F1 = {best_dev_metric:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping triggered after {epoch} epochs (patience = {args.patience}).")
                break

    total_training_time = time.time() - t_train_start
    print("\n" + "=" * 80)
    print("TRAINING FINISHED")
    print(f"Total time : {total_training_time:.1f}s")
    print(f"Best Epoch : {best_epoch} (Dev Macro F1 = {best_dev_metric:.4f})")
    print("=" * 80)

    # ---------------------------------------------------------
    # 5. Checkpoint Reload & Verification
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("CHECKPOINT RELOAD AND VALIDATION ON DEV HOLDOUT")
    print("=" * 80)
    print(f"Reloading checkpoint from: {best_checkpoint_path}")
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    reloaded_model = VideoTemporalTransformer(
        feature_dim=16,
        d_model=128,
        num_heads=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        num_classes=4,
        max_seq_len=32,
    ).to(device)
    reloaded_model.load_state_dict(checkpoint["model_state_dict"])
    reloaded_model.eval()
    print("Checkpoint loaded successfully.")

    # Re-evaluate reloaded model on development holdout
    final_dev_metrics = evaluate_dataset(reloaded_model, dev_loader, criterion, device)
    # Also evaluate on full training set to report TRAIN vs DEV
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    final_train_metrics = evaluate_dataset(reloaded_model, train_eval_loader, criterion, device)

    # Check numerical consistency
    saved_preds = checkpoint["dev_metrics"]["all_preds"]
    reloaded_preds = final_dev_metrics["all_preds"]
    assert saved_preds == reloaded_preds, "Predictions from reloaded checkpoint do not match saved predictions!"
    print("[PASS] Reloaded checkpoint predictions are 100% identical to the saved run.")

    # Check for NaN / Inf
    for p in reloaded_model.parameters():
        assert torch.isfinite(p).all(), "Non-finite parameter in reloaded model!"
    print("[PASS] Reloaded model parameters are 100% finite (0 NaN, 0 Inf).")

    # ---------------------------------------------------------
    # 6. Comprehensive Metrics Report Output
    # ---------------------------------------------------------
    print("\n" + "=" * 80)
    print("FINAL EVALUATION METRICS REPORT")
    print("=" * 80)

    print("\n--- Summary Performance Comparison ---")
    print(f"{'Metric':<25} {'Train Split':>15} {'Dev Holdout':>15}")
    print("-" * 60)
    print(f"{'Loss':<25} {final_train_metrics['loss']:>15.4f} {final_dev_metrics['loss']:>15.4f}")
    print(f"{'Accuracy':<25} {final_train_metrics['accuracy'] * 100:>14.2f}% {final_dev_metrics['accuracy'] * 100:>14.2f}%")
    print(f"{'Balanced Accuracy':<25} {final_train_metrics['balanced_accuracy'] * 100:>14.2f}% {final_dev_metrics['balanced_accuracy'] * 100:>14.2f}%")
    print(f"{'Macro Precision':<25} {final_train_metrics['macro_precision']:>15.4f} {final_dev_metrics['macro_precision']:>15.4f}")
    print(f"{'Macro Recall':<25} {final_train_metrics['macro_recall']:>15.4f} {final_dev_metrics['macro_recall']:>15.4f}")
    print(f"{'Macro F1':<25} {final_train_metrics['macro_f1']:>15.4f} {final_dev_metrics['macro_f1']:>15.4f}")
    print(f"{'Weighted F1':<25} {final_train_metrics['weighted_f1']:>15.4f} {final_dev_metrics['weighted_f1']:>15.4f}")

    print("\n--- Per-Class Performance (Development Holdout) ---")
    print(f"{'Class':<15} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10}")
    print("-" * 65)
    for c, name in enumerate(CLASS_NAMES):
        p = final_dev_metrics["per_class_precision"][name]
        r = final_dev_metrics["per_class_recall"][name]
        f1 = final_dev_metrics["per_class_f1"][name]
        sup = final_dev_metrics["true_distribution"][name]
        print(f"{name:<15} {p:>12.4f} {r:>12.4f} {f1:>12.4f} {sup:>10d}")

    print("\n--- Confusion Matrix (Development Holdout) ---")
    print("Rows: True Class | Columns: Predicted Class")
    print(f"{'':<15} {'Pred Very Low':>14} {'Pred Low':>12} {'Pred High':>12} {'Pred Very High':>16}")
    for i, name in enumerate(CLASS_NAMES):
        row = final_dev_metrics["confusion_matrix"][i]
        print(f"{name:<15} {row[0]:>14d} {row[1]:>12d} {row[2]:>12d} {row[3]:>16d}")

    print("\n--- Prediction Distribution vs True Distribution (Dev Holdout) ---")
    for c, name in enumerate(CLASS_NAMES):
        pred_cnt = final_dev_metrics["prediction_distribution"][name]
        true_cnt = final_dev_metrics["true_distribution"][name]
        print(f"  {name:<15}: Predicted = {pred_cnt:4d} ({pred_cnt/n_dev_seqs*100:5.1f}%) | True = {true_cnt:4d} ({true_cnt/n_dev_seqs*100:5.1f}%)")

    # Save detailed evaluation JSON
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_artifact = {
        "command": "python training/train_video_transformer.py",
        "seed": args.seed,
        "n_train_clips": n_train_clips,
        "n_dev_clips": n_dev_clips,
        "n_train_sequences": n_train_seqs,
        "n_dev_sequences": n_dev_seqs,
        "epochs_completed": len(train_loss_curve),
        "best_epoch": best_epoch,
        "train_loss_curve": train_loss_curve,
        "dev_loss_curve": dev_loss_curve,
        "dev_macro_f1_curve": dev_f1_curve,
        "train_metrics": final_train_metrics,
        "dev_metrics": final_dev_metrics,
        "class_weights": weights,
        "checkpoint_path": str(best_checkpoint_path),
        "parameter_count": total_params,
        "versions": {
            "schema_version": "2.0",
            "scaler_version": "1.0",
            "model_version": "1.0",
        },
        "data_availability": {
            "train_available": 3618,
            "train_missing": 1740,
            "validation_available": 0,
            "validation_missing": 1429,
            "test_available": 0,
            "test_missing": 1784,
            "official_validation_used": False,
            "official_test_used": False,
        },
    }

    # Clean non-serializable all_preds
    report_artifact["train_metrics"].pop("all_preds", None)
    report_artifact["dev_metrics"].pop("all_preds", None)

    report_path = REPORTS_DIR / "video_transformer_training_metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_artifact, f, indent=2)
    print(f"\n[SAVED] Comprehensive training report written to: {report_path}")

    print("\n" + "=" * 80)
    print("PHASE 4 TRAINING COMPLETED — AWAITING USER REVIEW")
    print("=" * 80)


if __name__ == "__main__":
    main()
