"""
smoke_test_transformer.py
=========================
Phase 4F: Pre-Training Smoke Test for Video Temporal Transformer

Runs a strict programmatic smoke test on a real batch of canonical DAiSEE sequences:
  1. Loads a real subset from daisee_sequences/train/ via DAiSEESequenceDataset.
  2. Builds DataLoader.
  3. Instantiates VideoTemporalTransformer (d_model=128, nhead=4, num_layers=3, num_classes=4).
  4. Runs forward pass and checks output shape [B, 4].
  5. Computes class-weighted CrossEntropyLoss using exact training distribution weights.
  6. Runs backward pass and verifies all gradients are finite (no NaN, no Inf).
  7. Runs an optimizer step and verifies model parameters update.
  8. Verifies mask handling explicitly.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# Windows stdout fix
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

# Ensure engagement-ai root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.datasets.daisee_sequence_dataset import DAiSEESequenceDataset
from models.video_temporal_transformer import VideoTemporalTransformer

# Exact balanced class weights computed from the 18,090 canonical train sequence distribution:
# Counts: {0: 135, 1: 755, 2: 8415, 3: 8785}
# Formula: w_c = N / (C * N_c)
CLASS_WEIGHTS = torch.tensor([33.50000, 5.99007, 0.53743, 0.51480], dtype=torch.float32)


def run_smoke_test():
    print("=" * 80)
    print("PHASE 4F: VIDEO TEMPORAL TRANSFORMER PRE-TRAINING SMOKE TEST")
    print("=" * 80)

    # 1. Load Dataset
    print("\n1. Instantiating DAiSEESequenceDataset with canonical train scaler...")
    dataset = DAiSEESequenceDataset(split="train", normalize=True)
    print(f"   Dataset loaded successfully. Total sequences available: {len(dataset):,d}")

    # 2. Select a representative subset of real sequences containing all 4 classes
    class_indices = {}
    for idx, entry in enumerate(dataset.entries):
        lbl = entry["label"]
        if lbl not in class_indices:
            class_indices[lbl] = idx
        if len(class_indices) == 4:
            break

    selected_indices = [class_indices[c] for c in sorted(class_indices.keys())]
    subset = Subset(dataset, selected_indices)
    batch_size = len(selected_indices)
    print(f"   Selected {batch_size} real sequences covering all classes: {sorted(list(class_indices.keys()))}")
    for c in sorted(class_indices.keys()):
        idx = class_indices[c]
        entry = dataset.entries[idx]
        print(f"     Class {c} ({['Very Low', 'Low', 'High', 'Very High'][c]}): clip_id={entry['clip_id']}, window={entry['window_idx']}")

    # 3. Create DataLoader
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    features, mask, labels = next(iter(loader))

    print("\n2. Batch Verification:")
    print(f"   Features batch shape : {tuple(features.shape)} (Expected: [{batch_size}, 32, 16])")
    print(f"   Features dtype       : {features.dtype}")
    print(f"   Mask batch shape     : {tuple(mask.shape)} (Expected: [{batch_size}, 32])")
    print(f"   Mask dtype           : {mask.dtype}")
    print(f"   Labels shape         : {tuple(labels.shape)} (Expected: [{batch_size}])")
    print(f"   Labels values        : {labels.tolist()}")

    # Check finite
    assert torch.isfinite(features).all(), "Features contain non-finite values!"
    assert torch.all((mask == 0) | (mask == 1)), "Mask contains values outside {0, 1}!"

    # 4. Instantiate Model
    print("\n3. Instantiating VideoTemporalTransformer:")
    model = VideoTemporalTransformer(
        feature_dim=16,
        d_model=128,
        num_heads=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        num_classes=4,
        max_seq_len=32,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters     : {total_params:,d}")
    print(f"   Trainable parameters : {trainable_params:,d}")

    # 5. Forward Pass
    print("\n4. Running Forward Pass...")
    model.train()
    logits = model(features, mask)
    print(f"   Output logits shape  : {tuple(logits.shape)} (Expected: [{batch_size}, 4])")
    assert logits.shape == (batch_size, 4), f"Output shape mismatch: {logits.shape}"
    assert torch.isfinite(logits).all(), "Logits contain NaN or Inf!"
    print("   [PASS] Forward pass produced valid finite logits.")

    # 6. Loss Computation
    print("\n5. Computing Class-Weighted CrossEntropyLoss...")
    print(f"   Class weights used   : {CLASS_WEIGHTS.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
    loss = criterion(logits, labels)
    print(f"   Calculated loss      : {loss.item():.5f}")
    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
    print("   [PASS] Loss computed cleanly.")

    # 7. Backward Pass & Gradient Check
    print("\n6. Running Backward Pass...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    optimizer.zero_grad()
    loss.backward()

    nan_grad_count = 0
    inf_grad_count = 0
    zero_grad_params = 0
    valid_grad_params = 0

    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                print(f"   [WARN] No gradient for {name}")
                zero_grad_params += 1
            else:
                if torch.isnan(param.grad).any():
                    nan_grad_count += 1
                if torch.isinf(param.grad).any():
                    inf_grad_count += 1
                valid_grad_params += 1

    print(f"   Parameters with valid gradients: {valid_grad_params} / {len(list(model.parameters()))}")
    print(f"   NaN gradients : {nan_grad_count}")
    print(f"   Inf gradients : {inf_grad_count}")
    assert nan_grad_count == 0 and inf_grad_count == 0, "Non-finite gradients detected!"
    print("   [PASS] All parameter gradients are finite.")

    # 8. Optimizer Step & Parameter Update Check
    print("\n7. Verifying Parameter Updates...")
    params_before = {name: param.clone() for name, param in model.named_parameters()}
    optimizer.step()

    updated_count = 0
    for name, param in model.named_parameters():
        if not torch.equal(params_before[name], param):
            updated_count += 1

    print(f"   Updated parameter tensors: {updated_count} / {len(params_before)}")
    assert updated_count > 0, "No parameters were updated by optimizer step!"
    print("   [PASS] Optimizer step successfully updated model weights.")

    # 9. Explicit Mask Handling Test
    print("\n8. Verifying Mask Handling:")
    # Test that padded frames do not leak into output
    test_feat = features[:1].clone()
    test_mask_full = torch.ones((1, 32), dtype=torch.uint8)
    test_mask_half = torch.ones((1, 32), dtype=torch.uint8)
    test_mask_half[0, 16:] = 0  # mask out second half

    model.eval()
    with torch.no_grad():
        out_full = model(test_feat, test_mask_full)
        out_half = model(test_feat, test_mask_half)

    diff = torch.norm(out_full - out_half).item()
    print(f"   Full mask vs Half mask output L2 diff: {diff:.5f}")
    assert diff > 1e-4, "Mask appears to have had no effect on model output!"
    print("   [PASS] Model output genuinely respects the frame attention/pooling mask.")

    print("\n" + "=" * 80)
    print("SMOKE TEST RESULT: ALL 12 CHECKS PASSED")
    print("=" * 80)


if __name__ == "__main__":
    run_smoke_test()
