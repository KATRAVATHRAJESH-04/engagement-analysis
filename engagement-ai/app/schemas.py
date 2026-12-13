"""
schemas.py — Pydantic v2 schemas for the YoomX Engagement AI Video-Only Service.
Enforces the canonical F=16, T=32 contract with strict nullable No-Fake rules.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Union
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Canonical Class Definition ──────────────────────────────────────────────
EngagementLevel = Literal["Very Low", "Low", "High", "Very High"]
PredictionStatus = Literal[
    "LIVE",
    "PROCESSING",
    "FACE_NOT_DETECTED",
    "MODEL_NOT_LOADED",
    "low_confidence",
    "error",
]


# ── Canonical 16-Feature Frame Model ─────────────────────────────────────────
class CanonicalVideoFrame(BaseModel):
    """
    Canonical 16-dimensional raw per-frame visual features.
    Accepts both canonical snake_case and JavaScript camelCase aliases.
    Exact index sequence:
      0: head_yaw
      1: head_pitch
      2: head_roll
      3: eye_aspect_ratio_left
      4: eye_aspect_ratio_right
      5: mouth_aspect_ratio
      6: approx_gaze_x
      7: approx_gaze_y
      8: eyebrow_raise_left
      9: eyebrow_raise_right
      10: face_centroid_x
      11: face_centroid_y
      12: face_bbox_area
      13: landmark_motion
      14: face_quality
      15: face_present
    """
    model_config = ConfigDict(populate_by_name=True)

    head_yaw: float = Field(0.0, alias="headYaw")
    head_pitch: float = Field(0.0, alias="headPitch")
    head_roll: float = Field(0.0, alias="headRoll")
    eye_aspect_ratio_left: float = Field(0.0, alias="eyeAspectRatioLeft")
    eye_aspect_ratio_right: float = Field(0.0, alias="eyeAspectRatioRight")
    mouth_aspect_ratio: float = Field(0.0, alias="mouthAspectRatio")
    approx_gaze_x: float = Field(0.0, alias="approxGazeX")
    approx_gaze_y: float = Field(0.0, alias="approxGazeY")
    eyebrow_raise_left: float = Field(0.0, alias="eyebrowRaiseLeft")
    eyebrow_raise_right: float = Field(0.0, alias="eyebrowRaiseRight")
    face_centroid_x: float = Field(0.0, alias="faceCentroidX")
    face_centroid_y: float = Field(0.0, alias="faceCentroidY")
    face_bbox_area: float = Field(0.0, alias="faceBboxArea")
    landmark_motion: float = Field(0.0, alias="landmarkMotion")
    face_quality: float = Field(0.0, alias="faceQuality")
    face_present: float = Field(0.0, alias="facePresent")

    @classmethod
    def zeros(cls) -> CanonicalVideoFrame:
        """Returns a deterministic zero vector with face_present=0.0."""
        return cls(
            head_yaw=0.0,
            head_pitch=0.0,
            head_roll=0.0,
            eye_aspect_ratio_left=0.0,
            eye_aspect_ratio_right=0.0,
            mouth_aspect_ratio=0.0,
            approx_gaze_x=0.0,
            approx_gaze_y=0.0,
            eyebrow_raise_left=0.0,
            eyebrow_raise_right=0.0,
            face_centroid_x=0.0,
            face_centroid_y=0.0,
            face_bbox_area=0.0,
            landmark_motion=0.0,
            face_quality=0.0,
            face_present=0.0,
        )

    def to_array(self) -> np.ndarray:
        """Returns float32 ndarray in exact canonical order 0-15."""
        arr = np.array([
            self.head_yaw,
            self.head_pitch,
            self.head_roll,
            self.eye_aspect_ratio_left,
            self.eye_aspect_ratio_right,
            self.mouth_aspect_ratio,
            self.approx_gaze_x,
            self.approx_gaze_y,
            self.eyebrow_raise_left,
            self.eyebrow_raise_right,
            self.face_centroid_x,
            self.face_centroid_y,
            self.face_bbox_area,
            self.landmark_motion,
            self.face_quality,
            self.face_present,
        ], dtype=np.float32)

        if not np.all(np.isfinite(arr)):
            raise ValueError("CanonicalVideoFrame contains NaN or Inf values")
        return arr


# ── Sequence Level Request Models ───────────────────────────────────────────
class VideoSequenceItem(BaseModel):
    """
    A single 32-frame sequence with 16 raw canonical features per frame.
    """
    participantId: str
    features: List[List[float]] = Field(
        ...,
        description="Raw canonical features [32, 16]. Must be unnormalized.",
    )
    mask: Optional[List[int]] = Field(
        None,
        description="Optional [32] mask (1=valid frame, 0=face unavailable). "
                    "If omitted, inferred: 1 if face_present >= 0.5 else 0.",
    )

    @field_validator("features")
    @classmethod
    def validate_features_shape_and_finite(cls, v: List[List[float]]) -> List[List[float]]:
        if len(v) != 32:
            raise ValueError(f"Expected sequence length T=32, got {len(v)}")
        for i, frame in enumerate(v):
            if len(frame) != 16:
                raise ValueError(f"Frame {i} expected F=16 features, got {len(frame)}")
            for j, val in enumerate(frame):
                if not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError(f"Frame {i} feature {j} is not a finite number: {val}")
        return v

    @field_validator("mask")
    @classmethod
    def validate_mask(cls, v: Optional[List[int]]) -> Optional[List[int]]:
        if v is not None:
            if len(v) != 32:
                raise ValueError(f"Expected mask length 32, got {len(v)}")
            for idx, m in enumerate(v):
                if m not in (0, 1):
                    raise ValueError(f"Mask element at index {idx} must be 0 or 1, got {m}")
        return v


class PredictSequenceRequest(BaseModel):
    """
    Request payload for batch sequence prediction.
    Expects RAW canonical video features in [32, 16] shape.
    """
    meetingId: str
    sequences: List[VideoSequenceItem] = Field(..., min_length=1, max_length=32)


# ── Streaming Frame Request Model ────────────────────────────────────────────
class StreamFrameRequest(BaseModel):
    """
    Single-frame ingestion payload for live WebRTC participants.
    Pushes frame into the participant's rolling 32-frame FIFO buffer.
    """
    model_config = ConfigDict(populate_by_name=True)

    meetingId: str
    participantId: str
    timestamp: Union[int, str]
    frame: Optional[CanonicalVideoFrame] = None
    faceDetected: bool = Field(True, description="False if face mesh did not detect a face")
    forceEval: bool = Field(False, description="Force evaluation regardless of stride interval")


# ── Response Models (Strictly Nullable for No-Fake Rule) ─────────────────────
class ParticipantEngagementResult(BaseModel):
    """
    Engagement prediction result for a participant.
    CRITICAL NO-FAKE RULE:
      If status is 'FACE_NOT_DETECTED', 'PROCESSING', or 'MODEL_NOT_LOADED',
      engagementScore, confidence, engagementLevel, and classProbabilities MUST BE null.
    """
    participantId: str
    timestamp: Union[int, str]
    status: PredictionStatus
    engagementScore: Optional[float] = Field(
        None,
        ge=0.0,
        le=100.0,
        description="Expected engagement score [0, 100]. Null if no face or still processing.",
    )
    engagementLevel: Optional[EngagementLevel] = Field(
        None,
        description="Discrete engagement class: Very Low, Low, High, or Very High. Null if no face.",
    )
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Softmax probability of predicted class. Null if no face.",
    )
    classProbabilities: Optional[Dict[str, float]] = Field(
        None,
        description="Softmax probabilities across all 4 classes. Null if no face.",
    )
    bufferFrames: Optional[int] = Field(
        None,
        description="Number of frames currently in the rolling buffer (1-32).",
    )
    modelVersion: str = "1.0"
    schemaVersion: str = "2.0"


class PredictSequenceResponse(BaseModel):
    meetingId: str
    predictions: List[ParticipantEngagementResult]
    inferenceLatencyMs: float
    modelLoaded: bool
    modelVersion: str


class StreamFrameResponse(BaseModel):
    meetingId: str
    participantId: str
    prediction: ParticipantEngagementResult
    inferenceLatencyMs: float


# ── Backward Compatibility Models (Legacy Endpoint /predict-engagement) ────
class LegacyVideoFeatures(BaseModel):
    """Backward compatibility model for existing clients sending 10 or 16 features."""
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    facePresent: Optional[float] = 0.0
    faceConfidence: Optional[float] = 0.0
    headYaw: Optional[float] = 0.0
    headPitch: Optional[float] = 0.0
    headRoll: Optional[float] = 0.0
    gazeX: Optional[float] = 0.0
    gazeY: Optional[float] = 0.0
    eyeOpenness: Optional[float] = 0.0
    faceVisibility: Optional[float] = 0.0
    activity: Optional[float] = 0.0

    # Optional 16-feature fields
    eyeAspectRatioLeft: Optional[float] = 0.0
    eyeAspectRatioRight: Optional[float] = 0.0
    mouthAspectRatio: Optional[float] = 0.0
    approxGazeX: Optional[float] = 0.0
    approxGazeY: Optional[float] = 0.0
    eyebrowRaiseLeft: Optional[float] = 0.0
    eyebrowRaiseRight: Optional[float] = 0.0
    faceCentroidX: Optional[float] = 0.0
    faceCentroidY: Optional[float] = 0.0
    faceBboxArea: Optional[float] = 0.0
    landmarkMotion: Optional[float] = 0.0
    faceQuality: Optional[float] = 0.0


class LegacyParticipantFeatures(BaseModel):
    """Legacy participant payload format."""
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    participantId: str
    timestamp: Union[int, str]
    video: Optional[LegacyVideoFeatures] = None
    videoMask: Optional[int] = 1
    # Ignored legacy fields
    audio: Optional[Dict[str, Any]] = None
    audioMask: Optional[int] = 0
    text: Optional[Dict[str, Any]] = None
    textMask: Optional[int] = 0
    interaction: Optional[Dict[str, Any]] = None
    interactionMask: Optional[int] = 0
    schemaVersion: Optional[str] = "1.0"
    # Optional raw 32-frame sequence if provided directly
    videoSequence: Optional[List[List[float]]] = None
    videoSequenceMask: Optional[List[int]] = None


class PredictEngagementRequest(BaseModel):
    """Legacy endpoint request model."""
    meetingId: str
    participants: List[LegacyParticipantFeatures] = Field(..., min_length=1, max_length=32)


class PredictEngagementResponse(BaseModel):
    """Legacy endpoint response model."""
    meetingId: str
    predictions: List[ParticipantEngagementResult]
    inferenceLatencyMs: float
    modelLoaded: bool
    modelVersion: str


# ── Health & Model Info Models ───────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    modelLoaded: bool
    modelVersion: str
    schemaVersion: str = "2.0"
    serviceVersion: str = "2.0.0"
    featureDim: int = 16
    sequenceLength: int = 32
    numClasses: int = 4
    backend: str
    device: str


class ModelInfoResponse(BaseModel):
    modelVersion: str
    schemaVersion: str
    architecture: str = "VideoTemporalTransformer"
    parameters: int = 400644
    inputDims: Dict[str, Any]
    sequenceContract: Dict[str, Any]
    numClasses: int = 4
    classLabels: List[str]
    scoreFormula: str
    trainingDataset: str
    modelLoaded: bool
    backend: str
