"""
app/cmose_inference.py
Exp6B multimodal inference engine.
Operates strictly under torch.no_grad(). Never modifies model weights.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .cmose_model import (
    CLASS_NAMES,
    GATE_NAMES,
    CrossAttentionGatedModel,
    load_cmose_model,
)
from .cmose_preprocessing import (
    OF_FEATURES,
    OF_FRAMES,
    MultimodalNormalizer,
    OpenFaceParticipantBuffer,
    ParticipantInferenceState,
    ParticipantStateManager,
)

logger = logging.getLogger(__name__)

# ── Engagement score mapping ─────────────────────────────────────────────────
# Derived from class probabilities. No fake percentages.
# Score = weighted expectation:
#   score = sum(prob[i] * score_anchor[i])  for i in 0..3
# Anchors: Highly Disengage=0, Disengage=33.33, Engage=66.67, Highly Engage=100
SCORE_ANCHORS = np.array([0.0, 33.3333, 66.6667, 100.0], dtype=np.float32)

FOCUS_LEVELS = {
    "Highly Disengage": "Low",
    "Disengage": "Low",
    "Engage": "High",
    "Highly Engage": "High",
}
PARTICIPATION_LEVELS = {
    "Highly Disengage": "Passive",
    "Disengage": "Passive",
    "Engage": "Active",
    "Highly Engage": "Active",
}


def _probs_to_score(probs: np.ndarray) -> float:
    """
    Engagement score [0..100] = probability-weighted anchor sum.
    This is derived from model probabilities, not fabricated.
    """
    return float(np.dot(probs, SCORE_ANCHORS))


class CmoseInferenceEngine:
    """
    Thread-safe inference engine for Experiment 6B supporting arbitrary active participants.
    Loaded once at service startup. model.eval() + no_grad() always.
    Features:
      - Native batched inference across arbitrary B participants
      - Strict per-participant state isolation
      - Per-participant failure containment (one failing participant never crashes others)
      - Stale data detection
      - Lifecycle hooks (join, feature update, inference, leave, reconnect)
    """

    def __init__(
        self,
        checkpoint_path: str,
        norm_stats_path: str,
        confidence_threshold: float = 0.45,
        inference_interval_seconds: float = 2.5,
        device: Optional[str] = None,
        max_active_participants: int = 100,
        stale_feature_timeout_seconds: float = 10.0,
        session_timeout_seconds: float = 300.0,
    ):
        self._ckpt_path = checkpoint_path
        self._norm_path = norm_stats_path
        self._threshold = confidence_threshold
        self._interval = inference_interval_seconds
        self._stale_timeout = stale_feature_timeout_seconds
        self.model_loaded = False
        self.metadata: Dict[str, Any] = {}
        self._device = self._resolve_device(device)
        self._model: Optional[CrossAttentionGatedModel] = None
        self._normalizer = MultimodalNormalizer(norm_stats_path)
        self._state_manager = ParticipantStateManager(
            max_active_participants=max_active_participants,
            stale_feature_timeout_seconds=stale_feature_timeout_seconds,
            session_timeout_seconds=session_timeout_seconds,
        )

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device:
            return torch.device(device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self) -> None:
        """Load model and normalizer. Call once at startup."""
        logger.info("Loading Exp6B model from %s ...", self._ckpt_path)
        self._normalizer.load()
        self._model, self.metadata = load_cmose_model(
            self._ckpt_path, self._device, verify_sha256=True
        )
        self.model_loaded = True
        logger.info(
            "Exp6B ready on %s | params=%d | val_f1=%.4f",
            self._device, self.metadata["num_parameters"], self.metadata["val_macro_f1"],
        )

    def push_openface_frame(
        self,
        meeting_id: str,
        participant_id: str,
        raw_frame: Optional[np.ndarray],
    ) -> None:
        """
        Push one raw OpenFace frame (43,) into participant buffer.
        Normalizes immediately before storing. Pass None if face not detected.
        """
        state = self._state_manager.get_or_create(meeting_id, participant_id)
        state.mark_feature_update()
        if raw_frame is not None:
            norm_frame = self._normalizer.normalize_openface_frame(raw_frame)
            state.of_buffer.push_frame(norm_frame)
        else:
            state.of_buffer.push_frame(None)

    def update_modalities(
        self,
        meeting_id: str,
        participant_id: str,
        i3d: Optional[np.ndarray] = None,
        bert: Optional[np.ndarray] = None,
        acoustics: Optional[np.ndarray] = None,
    ) -> None:
        """Update participant's latest I3D/BERT/acoustics features."""
        state = self._state_manager.get_or_create(meeting_id, participant_id)
        state.mark_feature_update()
        if i3d is not None:
            state.latest_i3d = self._normalizer.normalize_i3d(i3d)
        if bert is not None:
            state.latest_bert = self._normalizer.normalize_bert(bert)
        if acoustics is not None:
            state.latest_acoustics = self._normalizer.normalize_acoustics(acoustics)

    def remove_participant(self, meeting_id: str, participant_id: str) -> bool:
        """Clean removal of participant on LEAVE."""
        return self._state_manager.remove(meeting_id, participant_id)

    def reconnect_participant(self, meeting_id: str, participant_id: str) -> ParticipantInferenceState:
        """Reset state cleanly on RECONNECT."""
        return self._state_manager.reconnect(meeting_id, participant_id)

    def get_participant_state(self, meeting_id: str, participant_id: str) -> Optional[ParticipantInferenceState]:
        return self._state_manager.get(meeting_id, participant_id)

    def list_active_participants(self, meeting_id: Optional[str] = None) -> List[str]:
        return self._state_manager.list_participants(meeting_id)

    def predict(
        self,
        meeting_id: str,
        participant_id: str,
        i3d: np.ndarray,
        bert: np.ndarray,
        acoustics: np.ndarray,
        openface_frames: Optional[np.ndarray] = None,
        openface_mask: Optional[np.ndarray] = None,
        return_gates: bool = False,
    ) -> Dict[str, Any]:
        """Run multimodal inference for a single participant."""
        results = self.predict_batch(
            meeting_id=meeting_id,
            participant_items=[{
                "participant_id": participant_id,
                "i3d": i3d,
                "bert": bert,
                "acoustics": acoustics,
                "openface_frames": openface_frames,
                "openface_mask": openface_mask,
            }],
            return_gates=return_gates,
        )
        return results[0] if results else self._not_loaded_result(participant_id)

    def predict_batch(
        self,
        meeting_id: str,
        participant_items: List[Dict[str, Any]],
        return_gates: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Run high-performance batched inference across arbitrary B active participants.
        Native B-dimension model call under torch.no_grad().
        Strict isolation: input and output data matched 1-to-1 with participant_id.
        Failure isolation: if one participant fails, others proceed uninterrupted.
        """
        if not self.model_loaded or self._model is None:
            return [self._not_loaded_result(p.get("participant_id", "unknown")) for p in participant_items]

        if not participant_items:
            return []

        t_start = time.perf_counter()
        dev = self._device

        results: List[Dict[str, Any]] = [{} for _ in participant_items]
        valid_indices: List[int] = []
        batch_of: List[np.ndarray] = []
        batch_mask: List[np.ndarray] = []
        batch_i3d: List[np.ndarray] = []
        batch_bert: List[np.ndarray] = []
        batch_ac: List[np.ndarray] = []
        batch_states: List[ParticipantInferenceState] = []
        batch_stale_flags: List[bool] = []

        for idx, item in enumerate(participant_items):
            pid = item.get("participant_id", f"unknown_{idx}")
            try:
                state = self._state_manager.get_or_create(meeting_id, pid)
                state.mark_feature_update()
                is_stale = state.is_feature_stale(self._stale_timeout)

                # 1. Normalize non-OpenFace modalities
                raw_i3d = np.array(item["i3d"], dtype=np.float32)
                raw_bert = np.array(item["bert"], dtype=np.float32)
                raw_ac = np.array(item["acoustics"], dtype=np.float32)

                if raw_i3d.shape != (1024,):
                    raise ValueError(f"Participant {pid}: expected i3d shape (1024,), got {raw_i3d.shape}")
                if raw_bert.shape != (768,):
                    raise ValueError(f"Participant {pid}: expected bert shape (768,), got {raw_bert.shape}")
                if raw_ac.shape != (6,):
                    raise ValueError(f"Participant {pid}: expected acoustics shape (6,), got {raw_ac.shape}")

                n_i3d = self._normalizer.normalize_i3d(raw_i3d)
                n_bert = self._normalizer.normalize_bert(raw_bert)
                n_ac = self._normalizer.normalize_acoustics(raw_ac)

                # Store representations in state
                state.latest_i3d = n_i3d
                state.latest_bert = n_bert
                state.latest_acoustics = n_ac

                # 2. Get OpenFace sequence
                of_frames = item.get("openface_frames")
                of_mask = item.get("openface_mask")
                if of_frames is not None and of_mask is not None:
                    arr_of = np.array(of_frames, dtype=np.float32)
                    arr_mask = np.array(of_mask, dtype=bool)
                else:
                    arr_of, arr_mask = state.of_buffer.get_sequence()

                if arr_of.shape != (OF_FRAMES, OF_FEATURES):
                    raise ValueError(f"Participant {pid}: expected OpenFace shape ({OF_FRAMES}, {OF_FEATURES}), got {arr_of.shape}")
                if arr_mask.shape != (OF_FRAMES,):
                    raise ValueError(f"Participant {pid}: expected OpenFace mask shape ({OF_FRAMES},), got {arr_mask.shape}")

                # Collect for batch forward
                valid_indices.append(idx)
                batch_of.append(arr_of)
                batch_mask.append(arr_mask)
                batch_i3d.append(n_i3d)
                batch_bert.append(n_bert)
                batch_ac.append(n_ac)
                batch_states.append(state)
                batch_stale_flags.append(is_stale)

            except Exception as e:
                # FAILURE ISOLATION: one participant error does not fail the batch
                logger.error("[Inference Isolation] Participant %s failed: %s", pid, e)
                if pid in [p.get("participant_id") for p in participant_items]:
                    try:
                        st = self._state_manager.get(meeting_id, pid)
                        if st:
                            st.processing_status = "ERROR"
                            st.error_status = str(e)
                    except Exception:
                        pass
                results[idx] = {
                    "participant_id": pid,
                    "class_id": None,
                    "class_name": None,
                    "confidence": None,
                    "probabilities": None,
                    "engagement_score": None,
                    "focus_level": None,
                    "participation_level": None,
                    "status": "error",
                    "error_detail": str(e),
                    "inference_time_ms": 0.0,
                    "model_version": "6B",
                    "timestamp": item.get("timestamp"),
                }

        # Run batched forward pass if any valid participants exist
        if valid_indices:
            t_of_batch = torch.from_numpy(np.stack(batch_of)).to(dev)       # (B, 64, 43)
            t_mask_batch = torch.from_numpy(np.stack(batch_mask)).to(dev)   # (B, 64)
            t_i3d_batch = torch.from_numpy(np.stack(batch_i3d)).to(dev)     # (B, 1024)
            t_bert_batch = torch.from_numpy(np.stack(batch_bert)).to(dev)   # (B, 768)
            t_ac_batch = torch.from_numpy(np.stack(batch_ac)).to(dev)       # (B, 6)

            with torch.no_grad():
                if return_gates:
                    logits_batch, gates_batch = self._model(
                        t_of_batch, t_mask_batch, t_i3d_batch, t_bert_batch, t_ac_batch, return_gates=True
                    )
                else:
                    logits_batch = self._model(t_of_batch, t_mask_batch, t_i3d_batch, t_bert_batch, t_ac_batch)
                    gates_batch = None

            probs_batch = F.softmax(logits_batch, dim=-1).cpu().numpy()  # (B, 4)
            if gates_batch is not None:
                gates_np = gates_batch.cpu().numpy()  # (B, 5)
            else:
                gates_np = None

            batch_latency_ms = (time.perf_counter() - t_start) * 1000.0
            per_item_latency = round(batch_latency_ms / len(valid_indices), 2)

            for b_idx, orig_idx in enumerate(valid_indices):
                pid = participant_items[orig_idx].get("participant_id", f"unknown_{orig_idx}")
                probs = probs_batch[b_idx]
                class_id = int(np.argmax(probs))
                confidence = float(probs[class_id])
                class_name = CLASS_NAMES[class_id]
                engagement_score = _probs_to_score(probs)
                is_stale = batch_stale_flags[b_idx]

                if is_stale:
                    status = "stale"
                elif confidence >= self._threshold:
                    status = "LIVE"
                else:
                    status = "low_confidence"

                res_dict = {
                    "participant_id": pid,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "probabilities": {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(4)},
                    "engagement_score": round(engagement_score, 2),
                    "focus_level": FOCUS_LEVELS[class_name],
                    "participation_level": PARTICIPATION_LEVELS[class_name],
                    "status": status,
                    "inference_time_ms": per_item_latency,
                    "model_version": "6B",
                    "timestamp": participant_items[orig_idx].get("timestamp"),
                }

                if return_gates and gates_np is not None:
                    gw = gates_np[b_idx]
                    res_dict["gates"] = {GATE_NAMES[i]: round(float(gw[i]), 4) for i in range(5)}

                # Update per-participant state
                st = batch_states[b_idx]
                st.latest_prediction = res_dict
                st.latest_probabilities = res_dict["probabilities"]
                st.latest_confidence = res_dict["confidence"]
                st.latest_engagement_score = res_dict["engagement_score"]
                st.last_inference_time = time.time()
                st.processing_status = status
                st.error_status = None

                results[orig_idx] = res_dict

        return results

    def _not_loaded_result(self, participant_id: str) -> Dict[str, Any]:
        return {
            "participant_id": participant_id,
            "class_id": None,
            "class_name": None,
            "confidence": None,
            "probabilities": None,
            "engagement_score": None,
            "focus_level": None,
            "participation_level": None,
            "status": "MODEL_NOT_LOADED",
            "inference_time_ms": 0.0,
            "model_version": "none",
            "timestamp": None,
        }

    def get_state_manager(self) -> ParticipantStateManager:
        return self._state_manager

    def cleanup_stale(self) -> int:
        return self._state_manager.cleanup_stale()

    def active_participants(self) -> int:
        return self._state_manager.active_count()
