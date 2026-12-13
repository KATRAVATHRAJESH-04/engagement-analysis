"""
config.py — Settings for the YoomX Engagement AI Video-Only Service.
All configuration is loaded from environment variables with canonical defaults.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

_BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    # Service identity & contract versions
    SERVICE_NAME: str = "yoomx-engagement-ai"
    SERVICE_VERSION: str = "2.0.0"
    EXPECTED_SCHEMA_VERSION: str = "2.0"
    EXPECTED_MODEL_VERSION: str = "1.0"
    EXPECTED_SCALER_VERSION: str = "1.0"

    # Canonical video feature contract
    FPS: int = 8
    SEQUENCE_LENGTH: int = 32
    FEATURE_DIM: int = 16
    NUM_CLASSES: int = 4
    CANONICAL_CLASSES: List[str] = ["Very Low", "Low", "High", "Very High"]

    CANONICAL_FEATURE_NAMES: List[str] = [
        "head_yaw",
        "head_pitch",
        "head_roll",
        "eye_aspect_ratio_left",
        "eye_aspect_ratio_right",
        "mouth_aspect_ratio",
        "approx_gaze_x",
        "approx_gaze_y",
        "eyebrow_raise_left",
        "eyebrow_raise_right",
        "face_centroid_x",
        "face_centroid_y",
        "face_bbox_area",
        "landmark_motion",
        "face_quality",
        "face_present",
    ]

    # Security
    ENGAGEMENT_AI_KEY: str = os.getenv("ENGAGEMENT_AI_KEY", "")

    # Canonical Paths
    MODEL_PATH: str = os.getenv(
        "MODEL_PATH",
        str(_BASE_DIR / "checkpoints" / "video_temporal_transformer_daisee_v1.pt"),
    )
    MODEL_CONFIG_PATH: str = os.getenv(
        "MODEL_CONFIG_PATH",
        str(_BASE_DIR / "configs" / "video_model_config.json"),
    )
    FEATURE_SCHEMA_PATH: str = os.getenv(
        "FEATURE_SCHEMA_PATH",
        str(_BASE_DIR / "configs" / "video_feature_schema.json"),
    )
    NORMALIZATION_PATH: str = os.getenv(
        "NORMALIZATION_PATH",
        str(_BASE_DIR / "configs" / "video_train_scaler.json"),
    )

    # Inference settings
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))
    MAX_BATCH_SIZE: int = int(os.getenv("MAX_BATCH_SIZE", "32"))
    INFERENCE_TIMEOUT: float = float(os.getenv("INFERENCE_TIMEOUT", "3.0"))

    # Participant rolling buffer settings
    BUFFER_CAPACITY: int = 32
    STREAM_INFERENCE_INTERVAL_FRAMES: int = int(os.getenv("STREAM_INFERENCE_INTERVAL_FRAMES", "16"))
    BUFFER_CLEANUP_SECONDS: int = int(os.getenv("BUFFER_CLEANUP_SECONDS", "300"))

    # Rate limiting & CORS
    RATE_LIMIT_CALLS: int = int(os.getenv("RATE_LIMIT_CALLS", "60"))
    RATE_LIMIT_PERIOD: int = int(os.getenv("RATE_LIMIT_PERIOD", "60"))
    ALLOWED_ORIGINS: list = os.getenv("ALLOWED_ORIGINS", "*").split(",")

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
