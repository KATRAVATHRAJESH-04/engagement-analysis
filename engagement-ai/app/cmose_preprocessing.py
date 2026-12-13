"""
app/cmose_preprocessing.py
Multimodal feature normalization and OpenFace rolling buffer for Exp6B deployment.

OpenFace: 64 frames x 43 features (same temporal contract as training)
Other modalities: normalized using train-only statistics from normalization_statistics.json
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

logger = logging.getLogger(__name__)

# ── Exact 43 OpenFace features in training order ──────────────────────────────
OPENFACE_FEATURES = [
    "gaze_angle_x", "gaze_angle_y",
    "pose_Rx", "pose_Ry", "pose_Rz", "pose_Tx", "pose_Ty", "pose_Tz",
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU07_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r", "AU23_r",
    "AU25_r", "AU26_r", "AU45_r",
    "AU01_c", "AU02_c", "AU04_c", "AU05_c", "AU06_c", "AU07_c", "AU09_c",
    "AU10_c", "AU12_c", "AU14_c", "AU15_c", "AU17_c", "AU20_c", "AU23_c",
    "AU25_c", "AU26_c", "AU28_c", "AU45_c",
]
assert len(OPENFACE_FEATURES) == 43, "Must be exactly 43 OpenFace features"

OF_FRAMES = 64  # Temporal window: 64 frames
OF_FEATURES = 43


class MultimodalNormalizer:
    """
    Z-score normalization using train-only statistics.
    Formula: z = (x - mean) / std  (std clamped to >=1e-8 to avoid division by zero)
    """

    def __init__(self, norm_stats_path: str):
        self.path = norm_stats_path
        self._loaded = False
        self._i3d_mean: np.ndarray = np.zeros(1024, dtype=np.float32)
        self._i3d_std: np.ndarray = np.ones(1024, dtype=np.float32)
        self._bert_mean: np.ndarray = np.zeros(768, dtype=np.float32)
        self._bert_std: np.ndarray = np.ones(768, dtype=np.float32)
        self._acoustics_mean: np.ndarray = np.zeros(6, dtype=np.float32)
        self._acoustics_std: np.ndarray = np.ones(6, dtype=np.float32)
        self._of_mean: np.ndarray = np.zeros(43, dtype=np.float32)
        self._of_std: np.ndarray = np.ones(43, dtype=np.float32)
        self._of_feature_columns: List[str] = list(OPENFACE_FEATURES)

    def load(self) -> None:
        p = Path(self.path)
        if not p.exists():
            raise FileNotFoundError(f"Normalization statistics not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            norms = json.load(f)
        assert norms.get("fitted_on") == "training_split_only", (
            "Normalization was not fitted on training data only!"
        )
        self._i3d_mean = np.array(norms["I3D"]["mean"], dtype=np.float32)
        self._i3d_std = np.clip(np.array(norms["I3D"]["std"], dtype=np.float32), 1e-8, None)
        self._bert_mean = np.array(norms["BERT"]["mean"], dtype=np.float32)
        self._bert_std = np.clip(np.array(norms["BERT"]["std"], dtype=np.float32), 1e-8, None)
        self._acoustics_mean = np.array(norms["Acoustics"]["mean"], dtype=np.float32)
        self._acoustics_std = np.clip(np.array(norms["Acoustics"]["std"], dtype=np.float32), 1e-8, None)

        of = norms["OpenFace"]
        self._of_feature_columns = of["feature_columns"]
        assert len(self._of_feature_columns) == 43, "Expected 43 OpenFace columns"
        # Verify column ordering matches training
        for i, (a, b) in enumerate(zip(self._of_feature_columns, OPENFACE_FEATURES)):
            if a != b:
                raise RuntimeError(
                    f"OpenFace column mismatch at index {i}: "
                    f"stats file has '{a}', expected '{b}'"
                )
        self._of_mean = np.array(of["mean"], dtype=np.float32)
        self._of_std = np.clip(np.array(of["std"], dtype=np.float32), 1e-8, None)
        self._loaded = True
        logger.info("MultimodalNormalizer loaded from %s", p)

    def normalize_i3d(self, x: np.ndarray) -> np.ndarray:
        """x: (1024,) -> normalized (1024,)"""
        return (x.astype(np.float32) - self._i3d_mean) / self._i3d_std

    def normalize_bert(self, x: np.ndarray) -> np.ndarray:
        """x: (768,) -> normalized (768,)"""
        return (x.astype(np.float32) - self._bert_mean) / self._bert_std

    def normalize_acoustics(self, x: np.ndarray) -> np.ndarray:
        """x: (6,) -> normalized (6,)"""
        return (x.astype(np.float32) - self._acoustics_mean) / self._acoustics_std

    def normalize_openface_frame(self, frame: np.ndarray) -> np.ndarray:
        """frame: (43,) raw OpenFace row -> normalized (43,)"""
        return (frame.astype(np.float32) - self._of_mean) / self._of_std

    def normalize_openface_sequence(
        self, frames: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """
        frames: (64, 43) un-normalized OpenFace frames
        mask:   (64,) bool, True=real frame
        Returns: (64, 43) normalized, masked frames preserved as zero
        """
        normed = (frames.astype(np.float32) - self._of_mean) / self._of_std
        # Padded frames must remain zero
        normed[~mask] = 0.0
        return normed


def sample_openface_frames(arr: np.ndarray, max_frames: int = OF_FRAMES) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic uniform temporal sampling matching CMOSE dataset.py exactly:
    - If frames <= max_frames: keep all, pad to max_frames with 0 at the end, mask=True for valid.
    - If frames > max_frames: uniformly deterministically pick max_frames indices across sequence.
    """
    T, D = arr.shape
    if T <= max_frames:
        padded = np.zeros((max_frames, D), dtype=np.float32)
        padded[:T] = arr
        mask = np.zeros(max_frames, dtype=bool)
        mask[:T] = True
        return padded, mask
    else:
        indices = np.round(np.linspace(0, T - 1, max_frames)).astype(int)
        sampled = arr[indices]
        mask = np.ones(max_frames, dtype=bool)
        return sampled, mask


class OpenFaceParticipantBuffer:
    """
    Rolling buffer of exactly 64 frames x 43 features per participant.
    Real frames are normalized; padded frames are zero.
    """

    def __init__(self, capacity: int = OF_FRAMES):
        self._cap = capacity
        self._frames: deque = deque(maxlen=capacity)  # Each element: (43,) normalized numpy array
        self._lock = threading.Lock()
        self.last_updated = time.time()

    def push_frame(self, frame: Optional[np.ndarray]) -> None:
        """
        Push one normalized OpenFace frame (43,) or None if face not detected.
        None pushes a zero frame with mask=False.
        """
        with self._lock:
            if frame is None:
                self._frames.append(None)
            else:
                self._frames.append(frame.astype(np.float32))
            self.last_updated = time.time()

    def get_sequence(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            frames: (64, 43) float32 — zero-padded at end where fewer than 64
            mask:   (64,)    bool   — True where real frame exists

        Behavior matches training (dataset.py):
        - If fewer than 64 frames: real frames at [:n], zero-pad remainder at [n:], mask[:n]=True
        - If exactly 64: use as-is, mask=True for non-None
        - If more than 64: deque.maxlen ensures only last 64 are kept
        """
        with self._lock:
            buf = list(self._frames)

        frames = np.zeros((self._cap, OF_FEATURES), dtype=np.float32)
        mask = np.zeros(self._cap, dtype=bool)

        for i, f in enumerate(buf):
            if f is not None:
                frames[i] = f
                mask[i] = True
            # else: remains zeros, mask remains False

        return frames, mask

    def reset(self) -> None:
        """Clear all frames and reset buffer timestamp."""
        with self._lock:
            self._frames.clear()
            self.last_updated = time.time()

    def num_real_frames(self) -> int:
        with self._lock:
            return sum(1 for f in self._frames if f is not None)

    def total_frames(self) -> int:
        with self._lock:
            return len(self._frames)

    def is_ready(self) -> bool:
        """True when buffer has at least 64 total frames."""
        return self.total_frames() >= self._cap

    def is_all_missing(self) -> bool:
        return self.num_real_frames() == 0


class ParticipantInferenceState:
    """
    Independent per-participant inference state for arbitrary active participants.
    Strictly isolated: never shared between participants.
    Contains:
      - participant_id, meeting_id
      - of_buffer: independent rolling OpenFace buffer
      - latest representations for I3D, BERT, acoustics
      - latest prediction, probabilities, confidence, engagement score
      - last_inference_time, last_feature_time
      - processing_status, error_status
    """

    def __init__(self, participant_id: str, meeting_id: str):
        self.participant_id = participant_id
        self.meeting_id = meeting_id
        self.of_buffer = OpenFaceParticipantBuffer(capacity=OF_FRAMES)
        self.latest_i3d: Optional[np.ndarray] = None
        self.latest_bert: Optional[np.ndarray] = None
        self.latest_acoustics: Optional[np.ndarray] = None
        self.latest_prediction: Optional[dict] = None
        self.latest_probabilities: Optional[dict] = None
        self.latest_confidence: Optional[float] = None
        self.latest_engagement_score: Optional[float] = None
        self.last_inference_time: float = 0.0
        self.last_feature_time: float = time.time()
        self.created_at: float = time.time()
        self.processing_status: str = "INITIALIZING"
        self.error_status: Optional[str] = None
        self._lock = threading.Lock()

    # Aliases for backward compatibility
    @property
    def last_i3d(self) -> Optional[np.ndarray]:
        return self.latest_i3d

    @last_i3d.setter
    def last_i3d(self, v: Optional[np.ndarray]) -> None:
        self.latest_i3d = v

    @property
    def last_bert(self) -> Optional[np.ndarray]:
        return self.latest_bert

    @last_bert.setter
    def last_bert(self, v: Optional[np.ndarray]) -> None:
        self.latest_bert = v

    @property
    def last_acoustics(self) -> Optional[np.ndarray]:
        return self.latest_acoustics

    @last_acoustics.setter
    def last_acoustics(self, v: Optional[np.ndarray]) -> None:
        self.latest_acoustics = v

    @property
    def last_prediction(self) -> Optional[dict]:
        return self.latest_prediction

    @last_prediction.setter
    def last_prediction(self, v: Optional[dict]) -> None:
        self.latest_prediction = v

    def reset(self) -> None:
        """Reset state cleanly on participant reconnect. Zero leakage."""
        with self._lock:
            self.of_buffer.reset()
            self.latest_i3d = None
            self.latest_bert = None
            self.latest_acoustics = None
            self.latest_prediction = None
            self.latest_probabilities = None
            self.latest_confidence = None
            self.latest_engagement_score = None
            self.last_inference_time = 0.0
            self.last_feature_time = time.time()
            self.processing_status = "INITIALIZING"
            self.error_status = None

    def mark_feature_update(self) -> None:
        self.last_feature_time = time.time()
        if self.processing_status == "STALE":
            self.processing_status = "LIVE"

    def is_feature_stale(self, timeout_seconds: float) -> bool:
        return (time.time() - self.last_feature_time) > timeout_seconds

    def has_all_modalities(self) -> bool:
        return (
            self.latest_i3d is not None
            and self.latest_bert is not None
            and self.latest_acoustics is not None
            and self.of_buffer.is_ready()
        )


class ParticipantStateManager:
    """
    Dynamic thread-safe participant registry supporting UNLIMITED active participants.
    Manages Map<participant_id, ParticipantInferenceState>.
    Strict isolation: participant A never accesses participant B's state or buffer.
    """

    def __init__(
        self,
        max_active_participants: int = 100,
        stale_feature_timeout_seconds: float = 10.0,
        session_timeout_seconds: float = 300.0,
    ):
        self._states: Dict[str, ParticipantInferenceState] = {}
        self._lock = threading.Lock()
        self.max_participants = max_active_participants
        self.stale_timeout = stale_feature_timeout_seconds
        self.session_timeout = session_timeout_seconds

    def _key(self, meeting_id: str, participant_id: str) -> str:
        return f"{meeting_id}::{participant_id}"

    def get_or_create(self, meeting_id: str, participant_id: str) -> ParticipantInferenceState:
        """
        Get or dynamically create state for an active participant.
        Enforces MAX_ACTIVE_PARTICIPANTS strictly as a resource safety guard.
        """
        k = self._key(meeting_id, participant_id)
        with self._lock:
            if k in self._states:
                return self._states[k]

            # Resource safety limit check
            if len(self._states) >= self.max_participants:
                # Attempt to reclaim stale sessions first
                cutoff = time.time() - self.session_timeout
                stale_keys = [sk for sk, sv in self._states.items() if sv.of_buffer.last_updated < cutoff]
                for sk in stale_keys:
                    del self._states[sk]
                if len(self._states) >= self.max_participants:
                    logger.warning(
                        "Max active participants resource safety limit reached (%d). "
                        "Rejecting new participant registration.", self.max_participants
                    )
                    raise RuntimeError(
                        f"Resource limit reached: MAX_ACTIVE_PARTICIPANTS ({self.max_participants})"
                    )

            state = ParticipantInferenceState(participant_id, meeting_id)
            self._states[k] = state
            logger.info("[Registry] Registered participant: %s (total active=%d)", k, len(self._states))
            return state

    def get(self, meeting_id: str, participant_id: str) -> Optional[ParticipantInferenceState]:
        """Query state without creating."""
        k = self._key(meeting_id, participant_id)
        with self._lock:
            return self._states.get(k)

    def remove(self, meeting_id: str, participant_id: str) -> bool:
        """
        Cleanly remove participant on LEAVE.
        Frees memory and ensures no leftover state.
        """
        k = self._key(meeting_id, participant_id)
        with self._lock:
            if k in self._states:
                del self._states[k]
                logger.info("[Registry] Removed participant on leave: %s (remaining active=%d)", k, len(self._states))
                return True
            return False

    def reconnect(self, meeting_id: str, participant_id: str) -> ParticipantInferenceState:
        """
        Handle participant RECONNECT.
        Removes previous state and creates fresh instance with empty buffer.
        """
        k = self._key(meeting_id, participant_id)
        with self._lock:
            if k in self._states:
                del self._states[k]
            state = ParticipantInferenceState(participant_id, meeting_id)
            self._states[k] = state
            logger.info("[Registry] Reconnected participant with fresh state: %s", k)
            return state

    def list_participants(self, meeting_id: Optional[str] = None) -> List[str]:
        """List active participant IDs, optionally filtered by meeting_id."""
        with self._lock:
            if meeting_id:
                prefix = f"{meeting_id}::"
                return [k[len(prefix):] for k in self._states if k.startswith(prefix)]
            return [v.participant_id for v in self._states.values()]

    def cleanup_stale(self) -> int:
        """Purge sessions inactive longer than session_timeout."""
        cutoff = time.time() - self.session_timeout
        with self._lock:
            stale = [k for k, v in self._states.items() if v.of_buffer.last_updated < cutoff]
            for k in stale:
                del self._states[k]
        if stale:
            logger.info("[Registry] Purged %d stale participant sessions.", len(stale))
        return len(stale)

    def active_count(self) -> int:
        with self._lock:
            return len(self._states)
