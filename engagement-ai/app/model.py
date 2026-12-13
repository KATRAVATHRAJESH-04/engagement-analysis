"""
model.py — Video Temporal Transformer architecture and loader.
Shared between training, validation, and FastAPI serving.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

# Canonical architecture imported directly from canonical models directory
from models.video_temporal_transformer import (
    SinusoidalPositionalEncoding,
    VideoTemporalTransformer,
)

logger = logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[VideoTemporalTransformer, Dict[str, Any]]:
    """
    Load VideoTemporalTransformer from a training checkpoint.
    Verifies parameter finiteness and schema versioning.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    ckpt = torch.load(str(path), map_location=device)

    # Validate versioning metadata
    versions = ckpt.get("versions", {})
    schema_v = versions.get("schema_version", "unknown")
    model_v = versions.get("model_version", "unknown")
    scaler_v = versions.get("scaler_version", "unknown")

    if schema_v != "2.0" or model_v != "1.0":
        logger.warning(
            f"[ModelLoader] Checkpoint versions: schema={schema_v}, model={model_v}, scaler={scaler_v}"
        )

    hp = ckpt.get("hyperparameters", {})
    valid_keys = {
        "feature_dim",
        "d_model",
        "num_heads",
        "num_layers",
        "dim_feedforward",
        "dropout",
        "num_classes",
        "max_seq_len",
    }
    filtered_hp = {k: v for k, v in hp.items() if k in valid_keys}

    # Instantiate model
    model = VideoTemporalTransformer(**filtered_hp)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Verify parameter finiteness (0 NaN, 0 Inf)
    for name, param in model.named_parameters():
        if not torch.all(torch.isfinite(param)):
            raise ValueError(f"Model parameter '{name}' contains NaN or Inf!")

    logger.info(
        f"[ModelLoader] Successfully loaded VideoTemporalTransformer from {path} "
        f"({sum(p.numel() for p in model.parameters()):,d} parameters, epoch {ckpt.get('epoch')})"
    )

    return model, ckpt
