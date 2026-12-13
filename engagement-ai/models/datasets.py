import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class DAiSEEDataset(Dataset):
    """
    DAiSEE PyTorch Dataset.
    Loads clip-level normalized 136-dim features and engagement labels.
    """
    def __init__(self, manifest_path: str, split: str = "train"):
        super().__init__()
        self.split = split
        with open(manifest_path, 'r') as f:
            full_manifest = json.load(f)
            
        # Filter for specific split and successfully processed items
        self.items = [
            item for item in full_manifest 
            if item.get("split") == split and item.get("status") in ("ok", "cached")
        ]
        
    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        
        # Prefer normalized_npz if available, otherwise fallback to npz
        npz_path = item.get("normalized_npz", item.get("npz"))
        data = np.load(npz_path)
        
        features = data["features"]
        label = item["label"]
        
        # Return as tensors
        features_tensor = torch.tensor(features, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return features_tensor, label_tensor


class AMIDataset(Dataset):
    """
    AMI PyTorch Dataset.
    Loads window-level normalized 163-dim multimodal features and auxiliary targets.

    Continuous targets are log1p-normalized to handle zero-inflated integer counts
    (word_count, turn_count, dialogue_act_count) which would cause MSE to explode
    if left as raw values.
    """
    def __init__(self, manifest_path: str, split: str = "train"):
        super().__init__()
        self.split = split
        with open(manifest_path, 'r') as f:
            full_manifest = json.load(f)
            
        self.items = [
            item for item in full_manifest 
            if item.get("split") == split and item.get("status") in ("ok", "cached")
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        
        npz_path = item.get("normalized_npz", item.get("npz"))
        data = np.load(npz_path)
        
        features = data["features"]
        
        # Extract auxiliary targets
        aux_targets = item.get("auxiliary_targets", {})
        
        # Continuous targets — apply log1p to compress count-based values into
        # a bounded range. speaking_ratio is already [0,1] so log1p(r) ≈ r for small r.
        #   speaking_ratio     -> [0, 1]      => log1p -> [0, ~0.69]
        #   word_count         -> [0, ~200]   => log1p -> [0, ~5.3]
        #   turn_count         -> [0, ~20]    => log1p -> [0, ~3.0]
        #   dialogue_act_count -> [0, ~50]    => log1p -> [0, ~3.9]
        continuous = np.log1p([
            float(aux_targets.get("speaking_ratio", 0.0)),
            float(aux_targets.get("word_count", 0.0)),
            float(aux_targets.get("turn_count", 0.0)),
            float(aux_targets.get("dialogue_act_count", 0.0))
        ]).astype(np.float32)
        
        # Binary/categorical targets (BCE with Logits — no transformation needed)
        binary = np.array([
            1.0 if aux_targets.get("is_taking_notes", False) else 0.0,
            1.0 if aux_targets.get("has_hand_gesture", False) else 0.0
        ], dtype=np.float32)
        
        features_tensor = torch.tensor(features, dtype=torch.float32)
        continuous_tensor = torch.tensor(continuous, dtype=torch.float32)
        binary_tensor = torch.tensor(binary, dtype=torch.float32)
        
        return features_tensor, continuous_tensor, binary_tensor
