"""
scratch/phase9d_controlled_experiments.py
==========================================
Phase 9D: Controlled Improvement Experiments

RULES (NON-NEGOTIABLE):
  - Frozen checkpoint video_temporal_transformer_daisee_v1.pt is UNTOUCHED.
  - Official Test set is LOCKED. Never loaded, never evaluated.
  - Official Validation set is NOT used for model selection.
  - Model selection metric: Dev Holdout Macro F1 (internal 10% clip-level split, seed=42).
  - Architecture is FIXED: VideoTemporalTransformer 400,644 params.
  - Data contract FIXED: features=[32,16], mask=[32], classes=[0,1,2,3].

Experiments:
  A - Baseline Reproduction: CE + class weights (reproduce original training)
  B - Focal Loss (gamma=2) + class weights
  C - Label Smoothing (eps=0.1) + class weights
  D - Ordinal Aux Loss (CE + 0.5*OrdinalMSE) + class weights

Outputs:
  checkpoints/phase9d/exp_{A,B,C,D}.pt
  reports/phase9d_experiment_logs.json
  reports/phase9d_results.md
"""
from __future__ import annotations
import io, json, sys, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import DataLoader

try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
except AttributeError:
    pass

PROJECT_ROOT = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
sys.path.insert(0, str(PROJECT_ROOT))

from models.video_temporal_transformer import VideoTemporalTransformer
from training.datasets.daisee_sequence_dataset import (
    DAiSEESequenceDataset, create_clip_level_dev_split,
)

MANIFEST_PATH = PROJECT_ROOT / "splits" / "daisee_sequences_manifest.json"
SCALER_PATH   = PROJECT_ROOT / "configs" / "video_train_scaler.json"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "phase9d"
REPORTS_DIR     = PROJECT_ROOT / "reports"
BASELINE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "video_temporal_transformer_daisee_v1.pt"

CLASS_NAMES = ["Very Low", "Low", "High", "Very High"]
FIXED_HP = dict(
    feature_dim=16, d_model=128, num_heads=4, num_layers=3,
    dim_feedforward=256, dropout=0.1, num_classes=4, max_seq_len=32,
)
EPOCHS = 20
BATCH_SIZE = 64
LR = 5e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5
SEED = 42
DEV_RATIO = 0.1


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class alpha weighting."""
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_p  = F.log_softmax(logits, dim=-1)
        p      = torch.exp(log_p)
        p_t    = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        fw     = (1.0 - p_t) ** self.gamma
        if self.weight is not None:
            fw = fw * self.weight[targets]
        return (-fw * log_pt).mean()


class OrdinalAuxLoss(nn.Module):
    """CrossEntropy + lambda * MSE(expected_ordinal, true_ordinal)."""
    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ordinal_lambda: float = 0.5,
        num_classes: int = 4,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.ordinal_lambda = ordinal_lambda
        self.register_buffer("class_idx", torch.arange(num_classes, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss     = self.ce(logits, targets)
        probs       = F.softmax(logits, dim=-1)
        pred_ord    = (probs * self.class_idx).sum(dim=-1)
        ordinal_loss = F.mse_loss(pred_ord, targets.float())
        return ce_loss + self.ordinal_lambda * ordinal_loss


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def build_model(device: torch.device) -> VideoTemporalTransformer:
    return VideoTemporalTransformer(**FIXED_HP).to(device)


def evaluate(model, loader, criterion, device) -> Dict:
    model.eval()
    total_loss = total_n = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            feats, masks, labels = batch[0], batch[1], batch[2]
            feats  = feats.to(device)
            masks  = masks.to(device)
            labels = labels.to(device)
            logits = model(feats, masks)
            total_loss += criterion(logits, labels).item() * len(labels)
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            total_n += len(labels)
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    return {
        "loss":              total_loss / max(total_n, 1),
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1":          float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1":       float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision":   float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall":      float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {
            CLASS_NAMES[c]: float(f1_score(y_true, y_pred, labels=[c], average="macro", zero_division=0))
            for c in range(4)
        },
        "per_class_recall": {
            CLASS_NAMES[c]: float(recall_score(y_true, y_pred, labels=[c], average="macro", zero_division=0))
            for c in range(4)
        },
        "pred_dist": {CLASS_NAMES[c]: int(np.sum(y_pred == c)) for c in range(4)},
        "true_dist": {CLASS_NAMES[c]: int(np.sum(y_true == c)) for c in range(4)},
    }


def run_experiment(name, label, criterion, train_loader, dev_loader, device):
    print(f"\n{'='*80}")
    print(f"EXPERIMENT {name}: {label}")
    print(f"{'='*80}")
    set_seed(SEED)
    model = build_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / f"exp_{name}.pt"
    if ckpt_path.exists():
        print(f"  [RESUME] Found existing checkpoint {ckpt_path}. Loading saved metrics...")
        ckpt = torch.load(ckpt_path, map_location=device)
        dm = ckpt.get("dev_metrics")
        if dm is None:
            model.load_state_dict(ckpt["model_state_dict"])
            dm = evaluate(model, dev_loader, criterion, device)
        best_epoch = ckpt.get("epoch", 1)
        best_f1 = ckpt.get("best_dev_macro_f1", dm["macro_f1"])
        print(f"  Exp {name} restored from checkpoint. Best epoch={best_epoch}, Dev F1={best_f1:.4f}")
        return {
            "best_dev_metrics": dm,
            "epoch_logs": [{"epoch": best_epoch, "dev_macro_f1": best_f1}],
            "best_epoch": best_epoch,
            "ckpt_path": str(ckpt_path),
        }

    best_f1, best_epoch, patience_counter = -1.0, -1, 0
    best_metrics = {}
    epoch_logs = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        tl_sum = tn = 0
        for batch in train_loader:
            feats, masks, labels = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            optimizer.zero_grad()
            logits = model(feats, masks)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl_sum += loss.item() * len(labels)
            tn     += len(labels)
        scheduler.step()
        tl_avg = tl_sum / max(tn, 1)
        dm = evaluate(model, dev_loader, criterion, device)
        dt = time.time() - t0
        epoch_logs.append({
            "epoch": epoch, "train_loss": round(tl_avg, 5),
            "dev_loss": round(dm["loss"], 5), "dev_acc": round(dm["accuracy"]*100, 2),
            "dev_macro_f1": round(dm["macro_f1"], 4),
            "dev_per_class_recall": {k: round(v*100,1) for k,v in dm["per_class_recall"].items()},
        })
        print(
            f"  Ep {epoch:2d}/{EPOCHS} ({dt:.1f}s) | TrL={tl_avg:.4f} | DevL={dm['loss']:.4f} | "
            f"Acc={dm['accuracy']*100:.2f}% | F1={dm['macro_f1']:.4f} | "
            f"Recall=[{dm['per_class_recall']['Very Low']*100:.1f}% "
            f"{dm['per_class_recall']['Low']*100:.1f}% "
            f"{dm['per_class_recall']['High']*100:.1f}% "
            f"{dm['per_class_recall']['Very High']*100:.1f}%]"
        )
        if dm["macro_f1"] > best_f1:
            best_f1, best_epoch, best_metrics, patience_counter = dm["macro_f1"], epoch, dm, 0
            torch.save({
                "experiment": name, "label": label, "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_dev_macro_f1": best_f1, "dev_metrics": dm,
                "hyperparameters": FIXED_HP, "seed": SEED,
            }, ckpt_path)
            print(f"    -> Best saved (F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stop @ epoch {epoch}")
                break

    print(f"  Exp {name} done. Best epoch={best_epoch}, Dev F1={best_f1:.4f}")
    return {"best_dev_metrics": best_metrics, "epoch_logs": epoch_logs,
            "best_epoch": best_epoch, "ckpt_path": str(ckpt_path)}


def generate_report(results, labels_map, out_path):
    exps = ["A","B","C","D"]
    lines = ["# Phase 9D: Controlled Improvement Experiments\n"]
    lines.append(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    lines.append("**Frozen baseline**: `video_temporal_transformer_daisee_v1.pt` (UNTOUCHED)  ")
    lines.append("**Test set**: LOCKED (not evaluated)  ")
    lines.append("**Selection metric**: Internal Dev Holdout Macro F1\n")
    lines.append("---\n")
    lines.append("## Summary Comparison\n")
    lines.append("| Exp | Loss Strategy | Dev Acc | Bal Acc | Macro F1 | W-F1 | VL Recall | L Recall | H Recall | VH Recall | Best Epoch |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    best_exp, best_f1 = None, -1.0
    for exp in exps:
        if exp not in results: continue
        m  = results[exp]["best_dev_metrics"]
        ep = results[exp]["best_epoch"]
        lines.append(
            f"| **{exp}** | {labels_map[exp]} "
            f"| {m['accuracy']*100:.2f}% | {m['balanced_accuracy']*100:.2f}% "
            f"| **{m['macro_f1']*100:.2f}%** | {m['weighted_f1']*100:.2f}% "
            f"| {m['per_class_recall']['Very Low']*100:.1f}% "
            f"| {m['per_class_recall']['Low']*100:.1f}% "
            f"| {m['per_class_recall']['High']*100:.1f}% "
            f"| {m['per_class_recall']['Very High']*100:.1f}% | {ep} |"
        )
        if m["macro_f1"] > best_f1:
            best_f1, best_exp = m["macro_f1"], exp
    lines.append(f"\n**Winner: Experiment {best_exp}** ({labels_map.get(best_exp,'')}) Dev Macro F1 = **{best_f1*100:.2f}%**\n")
    lines.append("---\n")
    lines.append("## Frozen Baseline Reference\n")
    lines.append("| Set | Acc | Macro F1 |")
    lines.append("| :--- | :---: | :---: |")
    lines.append("| Official Validation | 41.02% | 27.31% |")
    lines.append("| Official Test (LOCKED) | 45.91% | 31.64% |")
    lines.append("| Internal Dev Holdout (frozen) | 57.28% | ~50% est. |\n")
    lines.append("---\n")
    for exp in exps:
        if exp not in results: continue
        m = results[exp]["best_dev_metrics"]
        lines.append(f"## Experiment {exp}: {labels_map[exp]}\n")
        lines.append("| Class | F1 | Recall | Predicted | True |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for c in CLASS_NAMES:
            lines.append(
                f"| **{c}** | {m['per_class_f1'].get(c,0)*100:.2f}% "
                f"| {m['per_class_recall'].get(c,0)*100:.2f}% "
                f"| {m['pred_dist'].get(c,0)} | {m['true_dist'].get(c,0)} |"
            )
        lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[REPORT] -> {out_path}")


def main():
    print("="*80)
    print("PHASE 9D: CONTROLLED IMPROVEMENT EXPERIMENTS")
    print("="*80)
    print(f"Baseline : {BASELINE_CHECKPOINT} (FROZEN, UNTOUCHED)")
    print("Test set : LOCKED")
    print(f"Device   : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)

    print("\n[1] Clip-level split (seed=42, dev_ratio=0.1)...")
    train_clips, dev_clips = create_clip_level_dev_split(
        manifest_path=MANIFEST_PATH, dev_ratio=DEV_RATIO, random_seed=SEED,
    )
    print(f"    Train={len(train_clips)} clips ({len(train_clips)*5} seqs) | Dev={len(dev_clips)} clips ({len(dev_clips)*5} seqs)")

    print("\n[2] Loading datasets into RAM...")
    t0 = time.time()
    train_ds = DAiSEESequenceDataset(
        manifest_path=MANIFEST_PATH, scaler_path=SCALER_PATH,
        split="train", clip_ids=train_clips, normalize=True, cache_in_memory=True,
    )
    dev_ds = DAiSEESequenceDataset(
        manifest_path=MANIFEST_PATH, scaler_path=SCALER_PATH,
        split="train", clip_ids=dev_clips, normalize=True, cache_in_memory=True,
    )
    print(f"    {time.time()-t0:.1f}s | Train={len(train_ds)} | Dev={len(dev_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    dev_loader   = DataLoader(dev_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    train_labels  = [e["label"] for e in train_ds.entries]
    lc = {c: train_labels.count(c) for c in range(4)}
    n_total = len(train_labels)
    weights = [n_total / (4.0 * max(lc[c], 1)) for c in range(4)]
    cwt = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"\n[3] Class weights: { {CLASS_NAMES[c]: round(weights[c],4) for c in range(4)} }")
    print(f"    Counts: { {CLASS_NAMES[c]: lc[c] for c in range(4)} }")

    labels_map = {
        "A": "CE + class weights (baseline repro)",
        "B": "Focal Loss gamma=2 + class weights",
        "C": "Label Smoothing eps=0.1 + class weights",
        "D": "Ordinal Aux Loss CE+0.5*MSE + class weights",
    }
    experiments = {
        "A": {"label": labels_map["A"], "criterion": nn.CrossEntropyLoss(weight=cwt)},
        "B": {"label": labels_map["B"], "criterion": FocalLoss(gamma=2.0, weight=cwt)},
        "C": {"label": labels_map["C"], "criterion": nn.CrossEntropyLoss(weight=cwt, label_smoothing=0.1)},
        "D": {"label": labels_map["D"], "criterion": OrdinalAuxLoss(weight=cwt, ordinal_lambda=0.5).to(device)},
    }

    all_results = {}
    for exp_name, exp_cfg in experiments.items():
        all_results[exp_name] = run_experiment(
            name=exp_name, label=exp_cfg["label"],
            criterion=exp_cfg["criterion"],
            train_loader=train_loader, dev_loader=dev_loader, device=device,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "phase9d_experiment_logs.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] -> {json_path}")

    generate_report(all_results, labels_map, REPORTS_DIR / "phase9d_results.md")

    print("\n" + "="*80)
    print("PHASE 9D COMPLETE")
    print("="*80)
    print(f"\n{'Exp':<6} {'Label':<55} {'MacroF1':>10} {'VL Recall':>10}")
    print("-"*85)
    for exp in ["A","B","C","D"]:
        if exp not in all_results: continue
        m = all_results[exp]["best_dev_metrics"]
        print(f"  {exp:<4} {labels_map[exp]:<55} {m['macro_f1']*100:>8.2f}%  {m['per_class_recall']['Very Low']*100:>8.1f}%")
    print("\nNext: select winner -> Phase 9E (Official Validation re-evaluation).")
    print("="*80)


if __name__ == "__main__":
    main()
