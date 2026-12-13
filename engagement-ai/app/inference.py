"""
inference.py — Video Temporal Transformer inference engine.
Performs single-pass batch inference on normalized [B, 32, 16] features with [B, 32] mask.
Enforces the 4-class expected score formula and strictly nullable outputs for ungrounded states.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import Settings, get_settings
from .model import load_model_from_checkpoint
from .schemas import EngagementLevel, ParticipantEngagementResult, PredictionStatus

logger = logging.getLogger(__name__)


class VideoInferenceEngine:
    """
    Inference engine for VideoTemporalTransformer.
    Loaded once at service startup; operates in eval mode under torch.no_grad().
    """

    LABELS = ["Very Low", "Low", "High", "Very High"]
    SCORE_WEIGHTS = np.array([0.0, 33.3333, 66.6667, 100.0], dtype=np.float32)

    def __init__(
        self,
        model_path: str,
        config_path: str,
        confidence_threshold: float = 0.50,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.config_path = config_path
        self.confidence_threshold = confidence_threshold
        self.model_loaded = False
        self.backend = "pytorch"

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = None
        self.checkpoint_metadata: Dict[str, Any] = {}

        self._init_model()

    def _init_model(self):
        path = Path(self.model_path)
        if not path.exists():
            logger.warning(
                f"[InferenceEngine] Checkpoint not found at: {path}. "
                "Service will run in MODEL_NOT_LOADED mode."
            )
            return

        try:
            self.model, self.checkpoint_metadata = load_model_from_checkpoint(str(path), self.device)
            self.model_loaded = True
            logger.info(
                f"[InferenceEngine] VideoTemporalTransformer successfully initialized on {self.device}."
            )
        except Exception as e:
            logger.error(f"[InferenceEngine] Failed to load model: {e}")
            self.model = None
            self.model_loaded = False
            raise

    def predict_batch(
        self,
        features: np.ndarray,
        mask: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Run inference on normalized features [B, 32, 16] and mask [B, 32].

        Returns:
            List of dicts containing:
              - 'engagementScore': float (0.0 to 100.0)
              - 'engagementLevel': str ("Very Low", "Low", "High", "Very High")
              - 'confidence': float (0.0 to 1.0)
              - 'classProbabilities': dict {class_name: prob}
              - 'status': str ("LIVE" | "low_confidence")
        """
        if not self.model_loaded or self.model is None:
            raise RuntimeError("MODEL_NOT_LOADED")

        feat = np.asarray(features, dtype=np.float32)
        m = np.asarray(mask, dtype=np.uint8)

        if feat.ndim == 2:
            feat = feat[np.newaxis, ...]
            m = m[np.newaxis, ...]

        B, T, F_dim = feat.shape
        if T != 32 or F_dim != 16:
            raise ValueError(f"Expected input shape [B, 32, 16], got [{B}, {T}, {F_dim}]")
        if m.shape != (B, 32):
            raise ValueError(f"Expected mask shape [{B}, 32], got {m.shape}")

        if not np.all(np.isfinite(feat)):
            raise ValueError("Input features contain NaN or Inf.")

        # Convert to torch tensors
        x_tensor = torch.from_numpy(feat).to(self.device)
        mask_tensor = torch.from_numpy(m).to(self.device)

        with torch.no_grad():
            logits = self.model(x_tensor, mask_tensor)  # [B, 4]
            probs = F.softmax(logits, dim=-1).cpu().numpy()  # [B, 4]

        if not np.all(np.isfinite(probs)):
            raise ValueError("Model output contains NaN or Inf.")

        results: List[Dict[str, Any]] = []
        for b in range(B):
            prob_b = probs[b]
            pred_idx = int(np.argmax(prob_b))
            conf = float(prob_b[pred_idx])

            # Expected engagement score: sum(p_c * weight_c)
            score = float(np.dot(prob_b, self.SCORE_WEIGHTS))
            score = max(0.0, min(100.0, score))  # Bound to [0, 100]

            level = self.LABELS[pred_idx]
            status = "low_confidence" if conf < self.confidence_threshold else "LIVE"

            prob_dict = {label: float(round(prob_b[i], 4)) for i, label in enumerate(self.LABELS)}

            results.append({
                "engagementScore": float(round(score, 2)),
                "engagementLevel": level,
                "confidence": float(round(conf, 4)),
                "classProbabilities": prob_dict,
                "status": status,
            })

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata and configuration."""
        settings = get_settings()
        hp = self.checkpoint_metadata.get("hyperparameters", {})
        versions = self.checkpoint_metadata.get("versions", {})

        return {
            "modelVersion": versions.get("model_version", settings.EXPECTED_MODEL_VERSION),
            "schemaVersion": versions.get("schema_version", settings.EXPECTED_SCHEMA_VERSION),
            "architecture": "VideoTemporalTransformer",
            "parameters": sum(p.numel() for p in self.model.parameters()) if self.model else 400644,
            "inputDims": {
                "features": [settings.SEQUENCE_LENGTH, settings.FEATURE_DIM],
                "mask": [settings.SEQUENCE_LENGTH],
            },
            "sequenceContract": {
                "sequence_length": settings.SEQUENCE_LENGTH,
                "feature_dim": settings.FEATURE_DIM,
                "fps": settings.FPS,
                "window_seconds": 4.0,
            },
            "numClasses": settings.NUM_CLASSES,
            "classLabels": self.LABELS,
            "scoreFormula": "E[score] = 0.0*P(0) + 33.3333*P(1) + 66.6667*P(2) + 100.0*P(3)",
            "trainingDataset": "DAiSEE (video-only)",
            "modelLoaded": self.model_loaded,
            "backend": self.backend,
        }
