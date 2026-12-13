"""
app/cmose_main.py
Experiment 6B multimodal FastAPI service.
Serves Exp6B (CrossAttentionGatedModel) at /api/engagement.
Provides backward-compatible /predict-engagement endpoint for Node.js EngagementService.ts.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .cmose_inference import CmoseInferenceEngine
from .cmose_schemas import (
    GateWeights,
    MultimodalParticipantInput,
    MultimodalPredictRequest,
    MultimodalPredictResponse,
    MultimodalPredictResult,
)
# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
CHECKPOINT_PATH = os.getenv(
    "CMOSE_CHECKPOINT_PATH",
    r"C:\CMOSE\training\experiments\cross_attention_gated_v2\checkpoints\best_model.pt",
)
NORM_STATS_PATH = os.getenv(
    "CMOSE_NORM_STATS_PATH",
    r"C:\CMOSE\processed\normalization_statistics.json",
)
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.45"))
INFERENCE_INTERVAL_SEC = float(os.getenv("INFERENCE_INTERVAL_SECONDS", "2.5"))
DEVICE = os.getenv("TORCH_DEVICE", None)
API_KEY = os.getenv("ENGAGEMENT_AI_KEY", "")
MAX_ACTIVE_PARTICIPANTS = int(os.getenv("MAX_ACTIVE_PARTICIPANTS", "100"))
STALE_FEATURE_TIMEOUT_SEC = float(os.getenv("STALE_FEATURE_TIMEOUT_SECONDS", "10.0"))
SESSION_TIMEOUT_SEC = float(os.getenv("SESSION_TIMEOUT_SECONDS", "300.0"))

# ── Global engine ─────────────────────────────────────────────────────────────
engine: Optional[CmoseInferenceEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = CmoseInferenceEngine(
        checkpoint_path=CHECKPOINT_PATH,
        norm_stats_path=NORM_STATS_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        inference_interval_seconds=INFERENCE_INTERVAL_SEC,
        device=DEVICE,
        max_active_participants=MAX_ACTIVE_PARTICIPANTS,
        stale_feature_timeout_seconds=STALE_FEATURE_TIMEOUT_SEC,
        session_timeout_seconds=SESSION_TIMEOUT_SEC,
    )
    try:
        engine.load()
        logger.info("Exp6B engine loaded successfully (max_active_participants=%d).", MAX_ACTIVE_PARTICIPANTS)
    except Exception as e:
        logger.error("Failed to load Exp6B model: %s", e)
        engine.model_loaded = False
    yield
    logger.info("Exp6B service shutting down.")


app = FastAPI(
    title="CMOSE Engagement AI — Experiment 6B (Unlimited Active Participants)",
    description="Multimodal engagement prediction: CrossAttention + Gated Fusion supporting arbitrary active participants",
    version="6.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


def _check_api_key(request: Request) -> None:
    if not API_KEY:
        return
    key = request.headers.get("X-API-Key", "")
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "modelLoaded": engine.model_loaded if engine else False,
        "modelVersion": "6B",
        "experiment": "6B — CrossAttentionGated",
        "valMacroF1": 0.661098569338732,
        "testMacroF1": 0.6439,
        "testAccuracy": 0.7498,
        "activeParticipants": engine.active_participants() if engine and engine.model_loaded else 0,
        "maxActiveParticipants": MAX_ACTIVE_PARTICIPANTS,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ── Participant Lifecycle Endpoints ───────────────────────────────────────────
@app.get("/api/engagement/participants")
async def list_active_participants(meeting_id: Optional[str] = None):
    """List all registered active participants."""
    if not engine:
        return {"participants": [], "count": 0, "max_active_participants": MAX_ACTIVE_PARTICIPANTS}
    plist = engine.list_active_participants(meeting_id)
    return {
        "participants": plist,
        "count": len(plist),
        "max_active_participants": MAX_ACTIVE_PARTICIPANTS,
    }


@app.get("/api/engagement/participants/{participant_id}")
async def get_participant(participant_id: str, meeting_id: str = "default"):
    """Query state of a specific active participant."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model engine not loaded")
    st = engine.get_participant_state(meeting_id, participant_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Participant {participant_id} not found")
    return {
        "participant_id": st.participant_id,
        "meeting_id": st.meeting_id,
        "processing_status": st.processing_status,
        "last_inference_time": st.last_inference_time,
        "last_feature_time": st.last_feature_time,
        "latest_prediction": st.latest_prediction,
        "error_status": st.error_status,
        "buffer_frames": st.of_buffer.total_frames(),
        "real_frames": st.of_buffer.num_real_frames(),
    }


@app.delete("/api/engagement/participants/{participant_id}")
async def remove_participant_route(participant_id: str, meeting_id: str = "default"):
    """Cleanly remove a participant state when they LEAVE."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model engine not loaded")
    removed = engine.remove_participant(meeting_id, participant_id)
    return {
        "participant_id": participant_id,
        "meeting_id": meeting_id,
        "removed": removed,
        "remaining_active": engine.active_participants(),
    }


@app.post("/api/engagement/participants/{participant_id}/reconnect")
async def reconnect_participant_route(participant_id: str, meeting_id: str = "default"):
    """Reset a participant state cleanly upon RECONNECT."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model engine not loaded")
    st = engine.reconnect_participant(meeting_id, participant_id)
    return {
        "participant_id": participant_id,
        "meeting_id": meeting_id,
        "status": "reconnected_fresh_state",
    }


# ── Multimodal predict endpoint ────────────────────────────────────────────────
@app.post("/api/engagement/predict", response_model=MultimodalPredictResponse)
async def predict_multimodal(request_body: MultimodalPredictRequest, request: Request):
    """
    Primary multimodal endpoint supporting arbitrary N active participants.
    Uses high-performance batched inference under torch.no_grad().
    """
    _check_api_key(request)
    t_start = time.perf_counter()

    if not engine or not engine.model_loaded:
        preds = [
            MultimodalPredictResult(
                participant_id=p.participant_id,
                timestamp=p.timestamp,
                status="MODEL_NOT_LOADED",
            )
            for p in request_body.participants
        ]
        return MultimodalPredictResponse(
            meeting_id=request_body.meeting_id,
            predictions=preds,
            inference_latency_ms=0.0,
            model_loaded=False,
            model_version="none",
        )

    # Prepare batch items
    participant_items = []
    for p in request_body.participants:
        # Push OpenFace frame to participant's rolling buffer if provided
        if p.openface is not None:
            of_raw = p.openface.to_numpy() if p.face_detected else None
            engine.push_openface_frame(request_body.meeting_id, p.participant_id, of_raw)

        participant_items.append({
            "participant_id": p.participant_id,
            "i3d": p.i3d,
            "bert": p.bert,
            "acoustics": p.acoustics,
            "timestamp": p.timestamp or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    # Run native batched inference
    batch_results = engine.predict_batch(
        meeting_id=request_body.meeting_id,
        participant_items=participant_items,
        return_gates=request_body.return_gates,
    )

    predictions: List[MultimodalPredictResult] = []
    for res in batch_results:
        gates = None
        if request_body.return_gates and res.get("gates"):
            g = res["gates"]
            gates = GateWeights(
                visual=g["visual"], i3d=g["i3d"], bert=g["bert"],
                audio=g["audio"], crossmodal=g["crossmodal"],
            )

        predictions.append(
            MultimodalPredictResult(
                participant_id=res["participant_id"],
                timestamp=res.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                status=res["status"],
                class_id=res.get("class_id"),
                class_name=res.get("class_name"),
                confidence=res.get("confidence"),
                probabilities=res.get("probabilities"),
                engagement_score=res.get("engagement_score"),
                focus_level=res.get("focus_level"),
                participation_level=res.get("participation_level"),
                gates=gates,
                inference_time_ms=res.get("inference_time_ms", 0.0),
                model_version="6B",
            )
        )

    latency_ms = (time.perf_counter() - t_start) * 1000.0
    return MultimodalPredictResponse(
        meeting_id=request_body.meeting_id,
        predictions=predictions,
        inference_latency_ms=round(latency_ms, 2),
        model_loaded=True,
        model_version="6B",
    )


# ── Backward-compatible endpoint for Node.js EngagementService.ts ─────────────
@app.post("/predict-engagement")
async def predict_engagement_compat(req: Request):
    """
    Backward-compatible endpoint for Node.js EngagementService.ts supporting arbitrary active participants.
    Returns nullable predictions if model not loaded.
    """
    _check_api_key(req)
    body = await req.json()
    meeting_id = body.get("meetingId", "unknown")
    participants = body.get("participants", [])
    t_start = time.perf_counter()

    if not engine or not engine.model_loaded:
        return {
            "meetingId": meeting_id,
            "predictions": [
                {
                    "participantId": p.get("participantId"),
                    "timestamp": p.get("timestamp"),
                    "status": "MODEL_NOT_LOADED",
                    "engagementScore": None,
                    "engagementLevel": None,
                    "confidence": None,
                    "classProbabilities": None,
                    "modelVersion": "none",
                }
                for p in participants
            ],
            "inferenceLatencyMs": 0.0,
            "modelLoaded": False,
            "modelVersion": "none",
        }

    # Prepare batch items
    participant_items = []
    for p in participants:
        pid = p.get("participantId", "unknown")
        # Push OpenFace frame if present
        of_raw_dict = p.get("openface")
        if of_raw_dict:
            from .cmose_schemas import OpenFaceFeatures
            try:
                of_feat = OpenFaceFeatures(**of_raw_dict)
                of_raw = of_feat.to_numpy()
                face_ok = bool(p.get("faceDetected", True))
            except Exception:
                of_raw = None
                face_ok = False
            engine.push_openface_frame(meeting_id, pid, of_raw if face_ok else None)

        participant_items.append({
            "participant_id": pid,
            "i3d": p.get("i3d", [0.0] * 1024),
            "bert": p.get("bert", [0.0] * 768),
            "acoustics": p.get("acoustics", [0.0] * 6),
            "timestamp": p.get("timestamp"),
        })

    # Run native batched inference
    batch_results = engine.predict_batch(
        meeting_id=meeting_id,
        participant_items=participant_items,
        return_gates=False,
    )

    level_map = {
        "Highly Disengage": "Very Low",
        "Disengage": "Low",
        "Engage": "High",
        "Highly Engage": "Very High",
    }

    preds = []
    for res in batch_results:
        cmose_name = res.get("class_name", "")
        frontend_level = level_map.get(cmose_name, cmose_name) if cmose_name else None

        preds.append({
            "participantId": res["participant_id"],
            "timestamp": res.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": res["status"],
            "engagementScore": res.get("engagement_score"),
            "engagementLevel": frontend_level,
            "rawClassName": cmose_name,
            "confidence": res.get("confidence"),
            "classProbabilities": res.get("probabilities"),
            "focusLevel": res.get("focus_level"),
            "participationLevel": res.get("participation_level"),
            "classId": res.get("class_id"),
            "modelVersion": "6B",
        })

    latency_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "meetingId": meeting_id,
        "predictions": preds,
        "inferenceLatencyMs": round(latency_ms, 2),
        "modelLoaded": True,
        "modelVersion": "6B",
    }
