"""
preprocessing.py — Video feature normalization and rolling buffer management.
Loads canonical training statistics from video_train_scaler.json.
Enforces single normalization pass and strict (meetingId, participantId) buffer isolation.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import Settings, get_settings
from .schemas import CanonicalVideoFrame, ParticipantEngagementResult

logger = logging.getLogger(__name__)


class VideoFeatureNormalizer:
    """
    Applies per-feature z-score normalization strictly according to video_train_scaler.json.
    Formula:
        normalized = ((features - mean) / std) * mask[..., None]
    Masked frames (mask == 0) are strictly preserved as exact zero vectors.
    """

    def __init__(self, scaler_path: str):
        self.scaler_path = scaler_path
        self.scaler_loaded = False
        self.mean: np.ndarray = np.zeros(16, dtype=np.float32)
        self.std: np.ndarray = np.ones(16, dtype=np.float32)
        self.feature_names: List[str] = []
        self.scaler_version: str = "unknown"
        self.schema_version: str = "unknown"

        self._load_scaler()

    def _load_scaler(self):
        path = Path(self.scaler_path)
        if not path.exists():
            raise FileNotFoundError(
                f"[VideoFeatureNormalizer] Scaler file not found at: {path}. "
                "Ensure configs/video_train_scaler.json exists."
            )

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.scaler_version = data.get("scaler_version", "unknown")
            self.schema_version = data.get("schema_version", "unknown")
            settings = get_settings()

            if self.scaler_version != settings.EXPECTED_SCALER_VERSION:
                raise ValueError(
                    f"Scaler version mismatch: expected {settings.EXPECTED_SCALER_VERSION}, "
                    f"got {self.scaler_version}"
                )
            if self.schema_version != settings.EXPECTED_SCHEMA_VERSION:
                raise ValueError(
                    f"Schema version mismatch: expected {settings.EXPECTED_SCHEMA_VERSION}, "
                    f"got {self.schema_version}"
                )

            self.feature_names = data.get("feature_names", settings.CANONICAL_FEATURE_NAMES)
            if len(self.feature_names) != 16:
                raise ValueError(f"Expected 16 features in scaler, found {len(self.feature_names)}")

            mean_map = data.get("mean_per_feature", {})
            std_map = data.get("std_per_feature", {})

            mean_list = [float(mean_map[name]) for name in settings.CANONICAL_FEATURE_NAMES]
            std_list = [float(std_map[name]) for name in settings.CANONICAL_FEATURE_NAMES]

            self.mean = np.array(mean_list, dtype=np.float32)
            self.std = np.array(std_list, dtype=np.float32)

            # Prevent division by zero
            self.std = np.where(self.std < 1e-8, 1.0, self.std)

            # Policy B check: face_present must have mean=0, std=1
            fp_idx = settings.CANONICAL_FEATURE_NAMES.index("face_present")
            if abs(self.mean[fp_idx] - 0.0) > 1e-6 or abs(self.std[fp_idx] - 1.0) > 1e-6:
                logger.warning(
                    f"[VideoFeatureNormalizer] Policy B face_present unexpected: "
                    f"mean={self.mean[fp_idx]}, std={self.std[fp_idx]}"
                )

            self.scaler_loaded = True
            logger.info(
                f"[VideoFeatureNormalizer] Scaler loaded successfully from {path} "
                f"(scaler_v={self.scaler_version}, schema_v={self.schema_version})."
            )
        except Exception as e:
            logger.error(f"[VideoFeatureNormalizer] Failed to load scaler: {e}")
            raise

    def normalize_sequence(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Normalize RAW features using canonical z-score statistics.
        Input:
            features: np.ndarray of shape (B, 32, 16) or (32, 16), float32
            mask:     np.ndarray of shape (B, 32) or (32,), uint8 or bool (1=valid, 0=masked)
        Returns:
            normalized: np.ndarray with same shape, float32
        Guarantees:
            Where mask == 0, normalized vector is strictly all zeros.
            Input raw features are not mutated.
        """
        if not self.scaler_loaded:
            raise RuntimeError("Scaler not loaded.")

        feat = np.asarray(features, dtype=np.float32)
        m = np.asarray(mask, dtype=np.float32)

        if not np.all(np.isfinite(feat)):
            raise ValueError("Input features contain NaN or Inf.")

        # Match dimensions for broadcasting
        # Mean/std are (16,)
        # Normalized: ((feat - mean) / std) * mask[..., None]
        normalized = ((feat - self.mean) / self.std) * (m[..., None] > 0.5).astype(np.float32)

        # Explicit enforcement: masked frames MUST be strictly 0.0
        # If mask is 0 at time t, force all features to exact 0.0
        if m.ndim == 1:
            zero_indices = np.where(m <= 0.5)[0]
            normalized[zero_indices, :] = 0.0
        elif m.ndim == 2:
            b_idx, t_idx = np.where(m <= 0.5)
            normalized[b_idx, t_idx, :] = 0.0

        return normalized.astype(np.float32)


class ParticipantBuffer:
    """Individual buffer for a single participant in a meeting."""

    def __init__(self, maxlen: int = 32):
        self.maxlen = maxlen
        self.frames: deque[Tuple[np.ndarray, int]] = deque(maxlen=maxlen)
        self.last_seen: float = time.time()
        self.last_prediction: Optional[ParticipantEngagementResult] = None
        self.frames_since_eval: int = 0

    def append(self, features: np.ndarray, mask_val: int):
        self.frames.append((features, mask_val))
        self.last_seen = time.time()
        self.frames_since_eval += 1

    def count(self) -> int:
        return len(self.frames)

    def is_full(self) -> bool:
        return len(self.frames) == self.maxlen

    def get_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (features: [32, 16], mask: [32]).
        If count < 32, pads on the left with zeros and mask=0.
        """
        feats = []
        masks = []
        for f, m in self.frames:
            feats.append(f)
            masks.append(m)

        count = len(feats)
        if count == 0:
            return np.zeros((self.maxlen, 16), dtype=np.float32), np.zeros(self.maxlen, dtype=np.uint8)

        feat_arr = np.array(feats, dtype=np.float32)
        mask_arr = np.array(masks, dtype=np.uint8)

        if count < self.maxlen:
            pad_len = self.maxlen - count
            feat_pad = np.zeros((pad_len, 16), dtype=np.float32)
            mask_pad = np.zeros(pad_len, dtype=np.uint8)
            feat_arr = np.vstack([feat_pad, feat_arr])
            mask_arr = np.concatenate([mask_pad, mask_arr])

        return feat_arr, mask_arr

    def is_all_missing(self) -> bool:
        """Returns True if every frame currently in buffer has mask == 0."""
        if not self.frames:
            return True
        return all(m == 0 for _, m in self.frames)


class ParticipantRollingBufferManager:
    """
    Authoritative manager for participant rolling buffers.
    Strictly keyed by (meetingId, participantId) to eliminate any cross-participant
    or cross-meeting contamination.
    """

    def __init__(self, capacity: int = 32, max_age_seconds: int = 300):
        self.capacity = capacity
        self.max_age_seconds = max_age_seconds
        self._buffers: Dict[Tuple[str, str], ParticipantBuffer] = {}
        self._lock = threading.Lock()

    def push_frame(
        self,
        meeting_id: str,
        participant_id: str,
        frame: Optional[CanonicalVideoFrame],
        face_detected: bool,
    ) -> Tuple[ParticipantBuffer, int]:
        """
        Pushes a single frame into the participant's rolling buffer.
        If face is not detected or frame is None, deterministic zero vector is stored with mask=0.
        """
        key = (meeting_id, participant_id)

        if not face_detected or frame is None:
            features = np.zeros(16, dtype=np.float32)
            mask_val = 0
        else:
            features = frame.to_array()
            # If face_present feature is 0.0, treat frame as masked
            mask_val = 1 if features[15] >= 0.5 else 0
            if mask_val == 0:
                features = np.zeros(16, dtype=np.float32)

        with self._lock:
            if key not in self._buffers:
                self._buffers[key] = ParticipantBuffer(maxlen=self.capacity)
            buf = self._buffers[key]
            buf.append(features, mask_val)
            count = buf.count()

        return buf, count

    def get_buffer(self, meeting_id: str, participant_id: str) -> Optional[ParticipantBuffer]:
        key = (meeting_id, participant_id)
        with self._lock:
            return self._buffers.get(key)

    def reset_buffer(self, meeting_id: str, participant_id: str):
        key = (meeting_id, participant_id)
        with self._lock:
            if key in self._buffers:
                del self._buffers[key]

    def cleanup_stale(self):
        """Removes participant buffers inactive for more than max_age_seconds."""
        now = time.time()
        with self._lock:
            stale_keys = [
                k for k, buf in self._buffers.items()
                if (now - buf.last_seen) > self.max_age_seconds
            ]
            for k in stale_keys:
                del self._buffers[k]
        if stale_keys:
            logger.info(f"[BufferManager] Cleaned up {len(stale_keys)} stale participant buffers.")
