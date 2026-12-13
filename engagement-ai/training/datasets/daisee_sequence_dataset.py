"""
daisee_sequence_dataset.py
==========================
Phase 4A: Canonical DAiSEE Sequence Dataset Implementation

Loads chronological feature sequences from the canonical .npz files:
  - Shape: (T=32, F=16), dtype=float32
  - Mask: (T=32,), dtype=uint8 {0, 1}
  - Labels: scalar int64 in {0, 1, 2, 3} (Official: 0=Very Low, 1=Low, 2=High, 3=Very High)
  - Applies canonical train scaler: ((features - mean) / std) * mask[..., None]
  - Masked frames remain strictly zero vectors.
  - Never collapses T=32 to T=1.
  - Never mixes participants.
  - Never fabricates or constructs labels from features.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CONFIGS_DIR = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\configs")
DEFAULT_MANIFEST = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\splits\daisee_sequences_manifest.json")
DEFAULT_SCALER = DEFAULT_CONFIGS_DIR / "video_train_scaler.json"

FEATURE_DIM = 16
SEQ_LEN = 32
VALID_LABELS = {0, 1, 2, 3}


class DAiSEESequenceDataset(Dataset):
    """
    PyTorch Dataset for canonical DAiSEE video-only sequences.

    Returns for each index:
        features: torch.FloatTensor of shape [32, 16] (normalized, masked frames = 0.0)
        mask:     torch.Tensor of shape [32] (uint8: 1=valid face, 0=absent/padded)
        label:    torch.LongTensor scalar in {0, 1, 2, 3}
    """

    def __init__(
        self,
        manifest_path: Union[str, Path] = DEFAULT_MANIFEST,
        scaler_path: Optional[Union[str, Path]] = DEFAULT_SCALER,
        split: Optional[str] = "train",
        clip_ids: Optional[Collection[str]] = None,
        normalize: bool = True,
        return_metadata: bool = False,
        cache_in_memory: bool = False,
    ):
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.scaler_path = Path(scaler_path) if scaler_path else None
        self.split = split
        self.normalize = normalize
        self.return_metadata = return_metadata
        self.cache_in_memory = cache_in_memory

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        # Load manifest
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            full_manifest = json.load(f)

        # Filter entries according to split and clip_ids
        self.entries: List[Dict] = []
        clip_filter = set(clip_ids) if clip_ids is not None else None

        for item in full_manifest:
            if self.split is not None and item.get("split") != self.split:
                continue
            if clip_filter is not None and item.get("clip_id") not in clip_filter:
                continue
            self.entries.append(item)

        if len(self.entries) == 0:
            raise ValueError(
                f"No sequences found for split='{self.split}'"
                f"{f' with {len(clip_filter)} clip_ids' if clip_filter else ''}."
            )

        # Load scaler parameters if normalization requested
        if self.normalize:
            if self.scaler_path is None or not self.scaler_path.exists():
                raise FileNotFoundError(f"Scaler required for normalization not found at: {self.scaler_path}")
            with open(self.scaler_path, "r", encoding="utf-8") as f:
                scaler_data = json.load(f)

            feat_names = scaler_data["feature_names"]
            if len(feat_names) != FEATURE_DIM:
                raise ValueError(f"Scaler feature_dim mismatch: expected {FEATURE_DIM}, got {len(feat_names)}")

            # Extract means and stds in canonical schema order
            self.mean = np.array([scaler_data["mean_per_feature"][name] for name in feat_names], dtype=np.float32)
            self.std = np.array([scaler_data["std_per_feature"][name] for name in feat_names], dtype=np.float32)

            # Safeguard: std must never be zero
            self.std = np.where(self.std == 0.0, 1.0, self.std)
        else:
            self.mean = None
            self.std = None

        # Optional in-memory caching for zero disk I/O during training epochs
        self._cached_data = None
        if self.cache_in_memory:
            self._cached_data = [self._load_item(i) for i in range(len(self.entries))]

    def __len__(self) -> int:
        return len(self.entries)

    def _load_item(self, idx: int):
        entry = self.entries[idx]
        npz_path = Path(entry["npz"])

        if not npz_path.exists():
            raise FileNotFoundError(f"Sequence NPZ file not found: {npz_path}")

        # Load raw data from NPZ
        with np.load(npz_path, allow_pickle=False) as data:
            raw_features = data["features"]  # float32[32, 16]
            raw_mask = data["mask"]          # uint8[32]
            label_val = int(data["label"])

        # 1. Validate features contract
        if raw_features.shape != (SEQ_LEN, FEATURE_DIM):
            raise ValueError(f"Invalid features shape {raw_features.shape} in {npz_path.name}; expected ({SEQ_LEN}, {FEATURE_DIM})")
        if raw_features.dtype != np.float32:
            raw_features = raw_features.astype(np.float32)

        # 2. Validate mask contract
        if raw_mask.shape != (SEQ_LEN,):
            raise ValueError(f"Invalid mask shape {raw_mask.shape} in {npz_path.name}; expected ({SEQ_LEN},)")
        if raw_mask.dtype != np.uint8:
            raw_mask = raw_mask.astype(np.uint8)

        # 3. Validate label contract
        if label_val not in VALID_LABELS:
            raise ValueError(f"Invalid label {label_val} in {npz_path.name}; must be in {VALID_LABELS}")

        # 4. Apply masked normalization
        if self.normalize:
            mask_float = raw_mask.astype(np.float32)[:, np.newaxis]  # shape [32, 1]
            features_norm = ((raw_features - self.mean) / self.std) * mask_float
        else:
            features_norm = raw_features

        features_tensor = torch.from_numpy(features_norm)  # float32[32, 16]
        mask_tensor = torch.from_numpy(raw_mask)            # uint8[32]
        label_tensor = torch.tensor(label_val, dtype=torch.long)

        if self.return_metadata:
            metadata = {
                "clip_id": entry["clip_id"],
                "subject_id": entry["subject_id"],
                "window_idx": int(entry["window_idx"]),
                "split": entry["split"],
                "npz": str(npz_path),
            }
            return features_tensor, mask_tensor, label_tensor, metadata

        return features_tensor, mask_tensor, label_tensor

    def __getitem__(self, idx: int):
        if self._cached_data is not None:
            return self._cached_data[idx]
        return self._load_item(idx)


def create_clip_level_dev_split(
    manifest_path: Union[str, Path] = DEFAULT_MANIFEST,
    dev_ratio: float = 0.1,
    random_seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Splits available source clips into training and development sets.

    CRITICAL SAFETY RULES ENFORCED:
      - Splitting is performed strictly at the SOURCE CLIP level.
      - All 5 sequence windows of any clip_id belong to the SAME split.
      - Never randomly redistributes sequence windows across splits.
      - Transparently designated as a 'development holdout', NOT official DAiSEE validation.

    Returns:
        train_clip_ids: list of clip_ids for model training
        dev_clip_ids:   list of clip_ids for development evaluation
    """
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Collect unique clip IDs and their labels/subject_ids
    clips_info = {}
    for item in manifest:
        cid = item["clip_id"]
        if cid not in clips_info:
            clips_info[cid] = {
                "label": item["label"],
                "subject_id": item["subject_id"],
            }

    unique_clips = sorted(list(clips_info.keys()))
    rng = np.random.RandomState(random_seed)
    
    # Stratify by label so both splits represent all 4 engagement classes
    label_to_clips = {0: [], 1: [], 2: [], 3: []}
    for cid in unique_clips:
        lbl = clips_info[cid]["label"]
        label_to_clips[lbl].append(cid)

    train_clips: List[str] = []
    dev_clips: List[str] = []

    for lbl in sorted(label_to_clips.keys()):
        c_list = label_to_clips[lbl]
        perm = rng.permutation(len(c_list))
        n_dev = max(1, int(round(len(c_list) * dev_ratio))) if len(c_list) > 1 else 0
        dev_idx = set(perm[:n_dev])

        for idx, cid in enumerate(c_list):
            if idx in dev_idx:
                dev_clips.append(cid)
            else:
                train_clips.append(cid)

    # Verify zero overlap between train and dev clips
    overlap = set(train_clips).intersection(set(dev_clips))
    assert len(overlap) == 0, f"Clip leakage detected: {overlap}"

    return sorted(train_clips), sorted(dev_clips)
