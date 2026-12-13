"""
app/cmose_schemas.py
Pydantic v2 schemas for Exp6B multimodal engagement endpoint.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


EngagementLevelCmose = Literal["Highly Disengage", "Disengage", "Engage", "Highly Engage"]
FocusLevel = Literal["Low", "High"]
ParticipationLevel = Literal["Passive", "Active"]
PredictionStatusCmose = Literal["LIVE", "PROCESSING", "FACE_NOT_DETECTED", "MODEL_NOT_LOADED", "low_confidence", "error"]


class OpenFaceFeatures(BaseModel):
    """43 raw OpenFace features in exact training order."""
    gaze_angle_x: float = 0.0
    gaze_angle_y: float = 0.0
    pose_Rx: float = 0.0
    pose_Ry: float = 0.0
    pose_Rz: float = 0.0
    pose_Tx: float = 0.0
    pose_Ty: float = 0.0
    pose_Tz: float = 0.0
    AU01_r: float = 0.0
    AU02_r: float = 0.0
    AU04_r: float = 0.0
    AU05_r: float = 0.0
    AU06_r: float = 0.0
    AU07_r: float = 0.0
    AU09_r: float = 0.0
    AU10_r: float = 0.0
    AU12_r: float = 0.0
    AU14_r: float = 0.0
    AU15_r: float = 0.0
    AU17_r: float = 0.0
    AU20_r: float = 0.0
    AU23_r: float = 0.0
    AU25_r: float = 0.0
    AU26_r: float = 0.0
    AU45_r: float = 0.0
    AU01_c: float = 0.0
    AU02_c: float = 0.0
    AU04_c: float = 0.0
    AU05_c: float = 0.0
    AU06_c: float = 0.0
    AU07_c: float = 0.0
    AU09_c: float = 0.0
    AU10_c: float = 0.0
    AU12_c: float = 0.0
    AU14_c: float = 0.0
    AU15_c: float = 0.0
    AU17_c: float = 0.0
    AU20_c: float = 0.0
    AU23_c: float = 0.0
    AU25_c: float = 0.0
    AU26_c: float = 0.0
    AU28_c: float = 0.0
    AU45_c: float = 0.0

    def to_numpy(self):
        import numpy as np
        return np.array([
            self.gaze_angle_x, self.gaze_angle_y,
            self.pose_Rx, self.pose_Ry, self.pose_Rz,
            self.pose_Tx, self.pose_Ty, self.pose_Tz,
            self.AU01_r, self.AU02_r, self.AU04_r, self.AU05_r, self.AU06_r,
            self.AU07_r, self.AU09_r, self.AU10_r, self.AU12_r, self.AU14_r,
            self.AU15_r, self.AU17_r, self.AU20_r, self.AU23_r, self.AU25_r,
            self.AU26_r, self.AU45_r,
            self.AU01_c, self.AU02_c, self.AU04_c, self.AU05_c, self.AU06_c,
            self.AU07_c, self.AU09_c, self.AU10_c, self.AU12_c, self.AU14_c,
            self.AU15_c, self.AU17_c, self.AU20_c, self.AU23_c, self.AU25_c,
            self.AU26_c, self.AU28_c, self.AU45_c,
        ], dtype="float32")


class MultimodalParticipantInput(BaseModel):
    participant_id: str
    timestamp: Optional[str] = None
    i3d: List[float] = Field(..., min_length=1024, max_length=1024)
    bert: List[float] = Field(..., min_length=768, max_length=768)
    acoustics: List[float] = Field(..., min_length=6, max_length=6)
    openface: Optional[OpenFaceFeatures] = None
    face_detected: bool = True


class MultimodalPredictRequest(BaseModel):
    meeting_id: str
    participants: List[MultimodalParticipantInput]
    return_gates: bool = False


class GateWeights(BaseModel):
    visual: float
    i3d: float
    bert: float
    audio: float
    crossmodal: float


class MultimodalPredictResult(BaseModel):
    participant_id: str
    timestamp: Optional[str]
    status: PredictionStatusCmose
    class_id: Optional[int] = None
    class_name: Optional[EngagementLevelCmose] = None
    confidence: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    engagement_score: Optional[float] = None
    focus_level: Optional[FocusLevel] = None
    participation_level: Optional[ParticipationLevel] = None
    gates: Optional[GateWeights] = None
    inference_time_ms: float = 0.0
    model_version: str = "6B"


class MultimodalPredictResponse(BaseModel):
    meeting_id: str
    predictions: List[MultimodalPredictResult]
    inference_latency_ms: float
    model_loaded: bool
    model_version: str
    experiment: str = "6B"
