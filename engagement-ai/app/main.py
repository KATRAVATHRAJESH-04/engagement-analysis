"""
main.py — YoomX Engagement AI Video-Only FastAPI Service.
Serves canonical 4-class Video Temporal Transformer (DAiSEE) at FPS=8, T=32, F=16.
Enforces the 15 mandatory scientific evaluation and serving rules.
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from .config import Settings, get_settings
from .inference import VideoInferenceEngine
from .preprocessing import ParticipantRollingBufferManager, VideoFeatureNormalizer
from .schemas import (
    CanonicalVideoFrame,
    HealthResponse,
    ModelInfoResponse,
    ParticipantEngagementResult,
    PredictEngagementRequest,
    PredictEngagementResponse,
    PredictSequenceRequest,
    PredictSequenceResponse,
    StreamFrameRequest,
    StreamFrameResponse,
)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()

# ── Global State (Loaded Once at Startup) ───────────────────────────────────
engine: Optional[VideoInferenceEngine] = None
normalizer: Optional[VideoFeatureNormalizer] = None
buffer_manager: Optional[ParticipantRollingBufferManager] = None


# ── FastAPI Lifespan ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, scaler, and buffer manager on startup; clean up on shutdown."""
    global engine, normalizer, buffer_manager

    logger.info("=" * 70)
    logger.info("  YoomX Engagement AI Service (Video-Only Canonical Pipeline)  ")
    logger.info("=" * 70)

    # 1. Load Scaler
    try:
        normalizer = VideoFeatureNormalizer(settings.NORMALIZATION_PATH)
        logger.info(f"[Startup] Scaler loaded: {settings.NORMALIZATION_PATH}")
    except Exception as e:
        logger.error(f"[Startup] Critical: Scaler load failure: {e}")
        raise RuntimeError(f"Failed to load scaler: {e}") from e

    # 2. Load Model Checkpoint
    try:
        engine = VideoInferenceEngine(
            model_path=settings.MODEL_PATH,
            config_path=settings.MODEL_CONFIG_PATH,
            confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        )
        if not engine.model_loaded:
            raise RuntimeError(f"Model could not be loaded from {settings.MODEL_PATH}")
        logger.info(f"[Startup] Model loaded: {settings.MODEL_PATH} on {engine.device}")
    except Exception as e:
        logger.error(f"[Startup] Critical: Model load failure: {e}")
        raise RuntimeError(f"Failed to load Video Temporal Transformer: {e}") from e

    # 3. Initialize Buffer Manager
    buffer_manager = ParticipantRollingBufferManager(
        capacity=settings.BUFFER_CAPACITY,
        max_age_seconds=settings.BUFFER_CLEANUP_SECONDS,
    )
    logger.info(f"[Startup] Buffer manager initialized (capacity={settings.BUFFER_CAPACITY} frames).")

    # 4. Mandatory Compatibility Verification Gate (Rule 8)
    info = engine.get_model_info()
    if info["schemaVersion"] != settings.EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Schema version mismatch: model={info['schemaVersion']}, expected={settings.EXPECTED_SCHEMA_VERSION}"
        )
    if normalizer.schema_version != settings.EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"Scaler schema mismatch: scaler={normalizer.schema_version}, expected={settings.EXPECTED_SCHEMA_VERSION}"
        )
    if info["inputDims"]["features"] != [settings.SEQUENCE_LENGTH, settings.FEATURE_DIM]:
        raise ValueError(f"Input dimensions mismatch: {info['inputDims']}")
    if info["numClasses"] != settings.NUM_CLASSES:
        raise ValueError(f"Num classes mismatch: {info['numClasses']}")

    logger.info("[Startup] Compatibility verification gate: PASS.")
    logger.info(f"[Startup] Service ready at port 8002. Active model: {info['architecture']} (400,644 params).")
    yield

    logger.info("[Shutdown] YoomX Engagement AI Service shutting down.")


# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="YoomX Video-Only Engagement AI",
    description="Real-time video temporal transformer engagement analysis for YoomX WebRTC conferencing",
    version="2.0.0",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url=None,
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)

# ── API Key Auth ──────────────────────────────────────────────────────────────
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    expected = settings.ENGAGEMENT_AI_KEY
    if not expected:
        return True
    if not api_key or api_key != expected:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return True


# ── Request Size Limit Middleware ───────────────────────────────────────────
@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > 1_048_576:  # 1 MB
        raise HTTPException(status_code=413, detail="Request payload too large (max 1 MB)")
    return await call_next(request)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    tags=["monitoring"],
)
async def health():
    """Returns service status, loaded model architecture, and versioning info."""
    model_loaded = engine is not None and engine.model_loaded
    model_v = engine.checkpoint_metadata.get("versions", {}).get("model_version", settings.EXPECTED_MODEL_VERSION) if engine else "none"
    device_str = str(engine.device) if engine else "none"
    backend_str = engine.backend if engine else "none"

    return HealthResponse(
        status="ok",
        modelLoaded=model_loaded,
        modelVersion=model_v,
        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
        serviceVersion=settings.SERVICE_VERSION,
        featureDim=settings.FEATURE_DIM,
        sequenceLength=settings.SEQUENCE_LENGTH,
        numClasses=settings.NUM_CLASSES,
        backend=backend_str,
        device=device_str,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model architecture and metadata",
    tags=["monitoring"],
)
async def model_info():
    """Returns full model architecture details, input dimensions, and scoring formula."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized")
    info = engine.get_model_info()
    return ModelInfoResponse(**info)


@app.post(
    "/predict-sequence",
    response_model=PredictSequenceResponse,
    summary="Batch sequence prediction on raw [32, 16] features",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)
async def predict_sequence(request: PredictSequenceRequest):
    """
    Accepts raw [32, 16] canonical feature sequences with optional [32] mask.
    Applies single normalization pass and runs Video Temporal Transformer inference.
    Enforces the NO-FAKE rule: if sum(mask) == 0, returns status FACE_NOT_DETECTED with null scores.
    """
    t_start = time.perf_counter()

    if engine is None or not engine.model_loaded or normalizer is None:
        raise HTTPException(status_code=503, detail="Model or normalizer not loaded")

    predictions: List[ParticipantEngagementResult] = []
    valid_sequences: List[np.ndarray] = []
    valid_masks: List[np.ndarray] = []
    valid_indices: List[int] = []

    for idx, seq_item in enumerate(request.sequences):
        raw_feats = np.array(seq_item.features, dtype=np.float32)  # [32, 16]

        if seq_item.mask is not None:
            mask = np.array(seq_item.mask, dtype=np.uint8)
        else:
            # Infer mask from face_present feature (index 15)
            mask = (raw_feats[:, 15] >= 0.5).astype(np.uint8)

        # Enforce canonical missing-face frame zeroing
        missing_frames = (mask == 0)
        raw_feats[missing_frames, :] = 0.0

        # Check NO-FAKE RULE: entire window has no valid face frames
        if int(np.sum(mask)) == 0:
            predictions.append(
                ParticipantEngagementResult(
                    participantId=seq_item.participantId,
                    timestamp=int(time.time() * 1000),
                    status="FACE_NOT_DETECTED",
                    engagementScore=None,
                    engagementLevel=None,
                    confidence=None,
                    classProbabilities=None,
                    bufferFrames=32,
                    modelVersion=settings.EXPECTED_MODEL_VERSION,
                    schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                )
            )
        else:
            # Single normalization pass
            norm_feats = normalizer.normalize_sequence(raw_feats, mask)
            valid_sequences.append(norm_feats)
            valid_masks.append(mask)
            valid_indices.append(idx)
            # Placeholder to maintain response ordering
            predictions.append(None)  # type: ignore

    # Run batch inference on all valid sequences
    if valid_sequences:
        batch_feats = np.stack(valid_sequences, axis=0)  # [B, 32, 16]
        batch_masks = np.stack(valid_masks, axis=0)      # [B, 32]

        try:
            batch_results = engine.predict_batch(batch_feats, batch_masks)
        except Exception as e:
            logger.error(f"[predict_sequence] Inference failure: {e}")
            raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

        for orig_idx, pred_dict in zip(valid_indices, batch_results):
            seq_item = request.sequences[orig_idx]
            predictions[orig_idx] = ParticipantEngagementResult(
                participantId=seq_item.participantId,
                timestamp=int(time.time() * 1000),
                status=pred_dict["status"],
                engagementScore=pred_dict["engagementScore"],
                engagementLevel=pred_dict["engagementLevel"],
                confidence=pred_dict["confidence"],
                classProbabilities=pred_dict["classProbabilities"],
                bufferFrames=32,
                modelVersion=settings.EXPECTED_MODEL_VERSION,
                schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
            )

    latency_ms = (time.perf_counter() - t_start) * 1000

    return PredictSequenceResponse(
        meetingId=request.meetingId,
        predictions=predictions,
        inferenceLatencyMs=round(latency_ms, 2),
        modelLoaded=engine.model_loaded,
        modelVersion=settings.EXPECTED_MODEL_VERSION,
    )


@app.post(
    "/stream-frame",
    response_model=StreamFrameResponse,
    summary="Ingest single frame into participant's rolling 32-frame buffer",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)
async def stream_frame(request: StreamFrameRequest):
    """
    State machine for live streaming frames:
      - Frames 1–31: status='PROCESSING', bufferFrames=count, score=null
      - Frame 32: status='LIVE' (or 'FACE_NOT_DETECTED' if all frames missing), score calculated
      - Frames >32: maintains FIFO rolling 32-frame buffer, evaluates on stride interval
    """
    t_start = time.perf_counter()

    if buffer_manager is None or normalizer is None or engine is None:
        raise HTTPException(status_code=503, detail="Service components not initialized")

    buf, count = buffer_manager.push_frame(
        meeting_id=request.meetingId,
        participant_id=request.participantId,
        frame=request.frame,
        face_detected=request.faceDetected,
    )

    # Periodic cleanup of stale buffers
    buffer_manager.cleanup_stale()

    # Case 1: Buffer still filling (Frames 1-31)
    if count < settings.BUFFER_CAPACITY:
        prediction = ParticipantEngagementResult(
            participantId=request.participantId,
            timestamp=request.timestamp,
            status="PROCESSING",
            engagementScore=None,
            engagementLevel=None,
            confidence=None,
            classProbabilities=None,
            bufferFrames=count,
            modelVersion=settings.EXPECTED_MODEL_VERSION,
            schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
        )
        latency_ms = (time.perf_counter() - t_start) * 1000
        return StreamFrameResponse(
            meetingId=request.meetingId,
            participantId=request.participantId,
            prediction=prediction,
            inferenceLatencyMs=round(latency_ms, 2),
        )

    # Case 2: Buffer full (32 frames) — check if entire window contains no faces
    if buf.is_all_missing():
        prediction = ParticipantEngagementResult(
            participantId=request.participantId,
            timestamp=request.timestamp,
            status="FACE_NOT_DETECTED",
            engagementScore=None,
            engagementLevel=None,
            confidence=None,
            classProbabilities=None,
            bufferFrames=count,
            modelVersion=settings.EXPECTED_MODEL_VERSION,
            schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
        )
        buf.last_prediction = prediction
        latency_ms = (time.perf_counter() - t_start) * 1000
        return StreamFrameResponse(
            meetingId=request.meetingId,
            participantId=request.participantId,
            prediction=prediction,
            inferenceLatencyMs=round(latency_ms, 2),
        )

    # Case 3: Buffer full and contains usable face frames
    should_eval = (
        request.forceEval
        or buf.last_prediction is None
        or buf.frames_since_eval >= settings.STREAM_INFERENCE_INTERVAL_FRAMES
    )

    if should_eval:
        raw_feats, mask = buf.get_arrays()
        norm_feats = normalizer.normalize_sequence(raw_feats, mask)

        try:
            preds = engine.predict_batch(norm_feats, mask)
            pred = preds[0]
            prediction = ParticipantEngagementResult(
                participantId=request.participantId,
                timestamp=request.timestamp,
                status=pred["status"],
                engagementScore=pred["engagementScore"],
                engagementLevel=pred["engagementLevel"],
                confidence=pred["confidence"],
                classProbabilities=pred["classProbabilities"],
                bufferFrames=count,
                modelVersion=settings.EXPECTED_MODEL_VERSION,
                schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
            )
            buf.last_prediction = prediction
            buf.frames_since_eval = 0
        except Exception as e:
            logger.error(f"[stream_frame] Inference failure: {e}")
            raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
    else:
        # Return latest cached prediction with current timestamp
        cached = buf.last_prediction
        if cached is not None:
            prediction = ParticipantEngagementResult(
                participantId=request.participantId,
                timestamp=request.timestamp,
                status=cached.status,
                engagementScore=cached.engagementScore,
                engagementLevel=cached.engagementLevel,
                confidence=cached.confidence,
                classProbabilities=cached.classProbabilities,
                bufferFrames=count,
                modelVersion=settings.EXPECTED_MODEL_VERSION,
                schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
            )
        else:
            prediction = ParticipantEngagementResult(
                participantId=request.participantId,
                timestamp=request.timestamp,
                status="LIVE",
                engagementScore=None,
                engagementLevel=None,
                confidence=None,
                classProbabilities=None,
                bufferFrames=count,
                modelVersion=settings.EXPECTED_MODEL_VERSION,
                schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
            )

    latency_ms = (time.perf_counter() - t_start) * 1000
    return StreamFrameResponse(
        meetingId=request.meetingId,
        participantId=request.participantId,
        prediction=prediction,
        inferenceLatencyMs=round(latency_ms, 2),
    )


@app.post(
    "/predict-engagement",
    response_model=PredictEngagementResponse,
    summary="Backward-compatible batch endpoint for Node.js backend",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)
async def predict_engagement(request: PredictEngagementRequest):
    """
    Compatibility endpoint for Node.js EngagementService.ts.
    The active model is video-only; audio, text, and interaction features are safely ignored.
    If full 32-frame sequence is provided in videoSequence, predicts sequence directly.
    Otherwise, treats participant.video as a streaming frame in the participant's rolling buffer.
    """
    t_start = time.perf_counter()

    if engine is None or not engine.model_loaded or normalizer is None or buffer_manager is None:
        # Model not loaded: return nullable predictions according to Rule 1
        predictions = [
            ParticipantEngagementResult(
                participantId=p.participantId,
                timestamp=p.timestamp,
                status="MODEL_NOT_LOADED",
                engagementScore=None,
                engagementLevel=None,
                confidence=None,
                classProbabilities=None,
                bufferFrames=None,
                modelVersion="none",
                schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
            )
            for p in request.participants
        ]
        latency_ms = (time.perf_counter() - t_start) * 1000
        return PredictEngagementResponse(
            meetingId=request.meetingId,
            predictions=predictions,
            inferenceLatencyMs=round(latency_ms, 2),
            modelLoaded=False,
            modelVersion="none",
        )

    predictions: List[ParticipantEngagementResult] = []

    for p in request.participants:
        # Path A: Explicit videoSequence provided
        if p.videoSequence is not None and len(p.videoSequence) == 32:
            raw_feats = np.array(p.videoSequence, dtype=np.float32)
            if p.videoSequenceMask is not None and len(p.videoSequenceMask) == 32:
                mask = np.array(p.videoSequenceMask, dtype=np.uint8)
            else:
                mask = (raw_feats[:, 15] >= 0.5).astype(np.uint8)

            if int(np.sum(mask)) == 0:
                predictions.append(
                    ParticipantEngagementResult(
                        participantId=p.participantId,
                        timestamp=p.timestamp,
                        status="FACE_NOT_DETECTED",
                        engagementScore=None,
                        engagementLevel=None,
                        confidence=None,
                        classProbabilities=None,
                        bufferFrames=32,
                        modelVersion=settings.EXPECTED_MODEL_VERSION,
                        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                    )
                )
            else:
                norm_feats = normalizer.normalize_sequence(raw_feats, mask)
                preds = engine.predict_batch(norm_feats, mask)
                pred = preds[0]
                predictions.append(
                    ParticipantEngagementResult(
                        participantId=p.participantId,
                        timestamp=p.timestamp,
                        status=pred["status"],
                        engagementScore=pred["engagementScore"],
                        engagementLevel=pred["engagementLevel"],
                        confidence=pred["confidence"],
                        classProbabilities=pred["classProbabilities"],
                        bufferFrames=32,
                        modelVersion=settings.EXPECTED_MODEL_VERSION,
                        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                    )
                )
        # Path B: Single frame streamed
        else:
            face_detected = True
            canonical_frame: Optional[CanonicalVideoFrame] = None

            if p.videoMask == 0 or p.video is None:
                face_detected = False
            else:
                v = p.video
                face_present_val = v.facePresent if v.facePresent is not None else 0.0
                if face_present_val < 0.5:
                    face_detected = False
                else:
                    canonical_frame = CanonicalVideoFrame(
                        head_yaw=v.headYaw or 0.0,
                        head_pitch=v.headPitch or 0.0,
                        head_roll=v.headRoll or 0.0,
                        eye_aspect_ratio_left=v.eyeAspectRatioLeft or (v.eyeOpenness or 0.0),
                        eye_aspect_ratio_right=v.eyeAspectRatioRight or (v.eyeOpenness or 0.0),
                        mouth_aspect_ratio=v.mouthAspectRatio or 0.0,
                        approx_gaze_x=v.approxGazeX or ((v.gazeX or 0.5) - 0.5) * 2.0,
                        approx_gaze_y=v.approxGazeY or ((v.gazeY or 0.5) - 0.5) * 2.0,
                        eyebrow_raise_left=v.eyebrowRaiseLeft or 0.15,
                        eyebrow_raise_right=v.eyebrowRaiseRight or 0.17,
                        face_centroid_x=v.faceCentroidX or 0.5,
                        face_centroid_y=v.faceCentroidY or 0.5,
                        face_bbox_area=v.faceBboxArea or (v.faceVisibility or 0.1),
                        landmark_motion=v.landmarkMotion or (v.activity or 0.0),
                        face_quality=v.faceQuality or (v.faceConfidence or 1.0),
                        face_present=face_present_val,
                    )

            buf, count = buffer_manager.push_frame(
                meeting_id=request.meetingId,
                participant_id=p.participantId,
                frame=canonical_frame,
                face_detected=face_detected,
            )

            if count < settings.BUFFER_CAPACITY:
                predictions.append(
                    ParticipantEngagementResult(
                        participantId=p.participantId,
                        timestamp=p.timestamp,
                        status="PROCESSING",
                        engagementScore=None,
                        engagementLevel=None,
                        confidence=None,
                        classProbabilities=None,
                        bufferFrames=count,
                        modelVersion=settings.EXPECTED_MODEL_VERSION,
                        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                    )
                )
            elif buf.is_all_missing():
                predictions.append(
                    ParticipantEngagementResult(
                        participantId=p.participantId,
                        timestamp=p.timestamp,
                        status="FACE_NOT_DETECTED",
                        engagementScore=None,
                        engagementLevel=None,
                        confidence=None,
                        classProbabilities=None,
                        bufferFrames=count,
                        modelVersion=settings.EXPECTED_MODEL_VERSION,
                        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                    )
                )
            else:
                raw_feats, mask = buf.get_arrays()
                norm_feats = normalizer.normalize_sequence(raw_feats, mask)
                preds = engine.predict_batch(norm_feats, mask)
                pred = preds[0]
                predictions.append(
                    ParticipantEngagementResult(
                        participantId=p.participantId,
                        timestamp=p.timestamp,
                        status=pred["status"],
                        engagementScore=pred["engagementScore"],
                        engagementLevel=pred["engagementLevel"],
                        confidence=pred["confidence"],
                        classProbabilities=pred["classProbabilities"],
                        bufferFrames=count,
                        modelVersion=settings.EXPECTED_MODEL_VERSION,
                        schemaVersion=settings.EXPECTED_SCHEMA_VERSION,
                    )
                )

    latency_ms = (time.perf_counter() - t_start) * 1000

    return PredictEngagementResponse(
        meetingId=request.meetingId,
        predictions=predictions,
        inferenceLatencyMs=round(latency_ms, 2),
        modelLoaded=True,
        modelVersion=settings.EXPECTED_MODEL_VERSION,
    )
