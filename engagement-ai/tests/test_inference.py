"""
test_inference.py — Unit tests for VideoFeatureNormalizer, ParticipantRollingBufferManager,
and VideoInferenceEngine (Phase 5).
"""
import numpy as np
import pytest
import torch

from app.config import get_settings
from app.inference import VideoInferenceEngine
from app.preprocessing import ParticipantBuffer, ParticipantRollingBufferManager, VideoFeatureNormalizer
from app.schemas import CanonicalVideoFrame


# ── 1. Normalization Tests ───────────────────────────────────────────────────
def test_normalization_valid_frame_matches_scaler_math():
    """Verify that a valid frame (mask=1) strictly follows ((features - mean) / std)."""
    settings = get_settings()
    normalizer = VideoFeatureNormalizer(settings.NORMALIZATION_PATH)

    raw_features = np.random.uniform(low=-10.0, high=10.0, size=(1, 32, 16)).astype(np.float32)
    mask = np.ones((1, 32), dtype=np.uint8)

    normalized = normalizer.normalize_sequence(raw_features, mask)

    expected = (raw_features - normalizer.mean) / normalizer.std
    assert np.allclose(normalized, expected, atol=1e-5), "Normalized features do not match expected formula"


def test_normalization_masked_frame_becomes_exact_zero():
    """Verify that any frame with mask=0 is strictly forced to an exact zero vector."""
    settings = get_settings()
    normalizer = VideoFeatureNormalizer(settings.NORMALIZATION_PATH)

    raw_features = np.ones((1, 32, 16), dtype=np.float32) * 5.0
    mask = np.ones((1, 32), dtype=np.uint8)
    mask[0, 10:] = 0  # Mask out frames 10..31

    normalized = normalizer.normalize_sequence(raw_features, mask)

    # Valid frames should not be zero
    assert not np.all(normalized[0, 0] == 0.0)
    # Masked frames MUST be strictly all zeros
    assert np.all(normalized[0, 10:] == 0.0), "Masked frames are not exact zeros"
    assert np.sum(np.abs(normalized[0, 10:])) == 0.0


# ── 2. Rolling Buffer Tests ──────────────────────────────────────────────────
def test_buffer_progression_1_to_33_frames():
    """Test buffer accumulation from 1 to 31 frames, 32 frames, and 33rd rolling frame."""
    manager = ParticipantRollingBufferManager(capacity=32)
    frame = CanonicalVideoFrame.zeros()
    frame.face_present = 1.0

    # 1 Frame
    buf, count = manager.push_frame("meeting-1", "user-1", frame, face_detected=True)
    assert count == 1
    assert not buf.is_full()

    # Push up to 31 frames
    for _ in range(30):
        buf, count = manager.push_frame("meeting-1", "user-1", frame, face_detected=True)
    assert count == 31
    assert not buf.is_full()

    # 32nd Frame (Full)
    buf, count = manager.push_frame("meeting-1", "user-1", frame, face_detected=True)
    assert count == 32
    assert buf.is_full()

    # 33rd Frame (Rolling FIFO)
    # Create distinct frame to verify rolling
    new_frame = CanonicalVideoFrame.zeros()
    new_frame.head_yaw = 45.0
    new_frame.face_present = 1.0

    buf, count = manager.push_frame("meeting-1", "user-1", new_frame, face_detected=True)
    assert count == 32  # Stays at capacity
    feats, masks = buf.get_arrays()
    assert feats.shape == (32, 16)
    # Latest frame must be the newest one
    assert feats[-1, 0] == 45.0


def test_buffer_isolation_participants_and_meetings():
    """Verify that participant A never contaminates participant B, and meeting A never contaminates meeting B."""
    manager = ParticipantRollingBufferManager(capacity=32)

    frame_a = CanonicalVideoFrame.zeros()
    frame_a.head_yaw = 10.0
    frame_a.face_present = 1.0

    frame_b = CanonicalVideoFrame.zeros()
    frame_b.head_yaw = 20.0
    frame_b.face_present = 1.0

    # Push to participant A in meeting 1
    manager.push_frame("meeting-1", "user-A", frame_a, face_detected=True)
    # Push to participant B in meeting 1
    manager.push_frame("meeting-1", "user-B", frame_b, face_detected=True)
    # Push to participant A in meeting 2
    manager.push_frame("meeting-2", "user-A", frame_a, face_detected=True)

    buf_1a = manager.get_buffer("meeting-1", "user-A")
    buf_1b = manager.get_buffer("meeting-1", "user-B")
    buf_2a = manager.get_buffer("meeting-2", "user-A")

    assert buf_1a is not None and buf_1b is not None and buf_2a is not None
    assert buf_1a is not buf_1b
    assert buf_1a is not buf_2a

    feats_1a, _ = buf_1a.get_arrays()
    feats_1b, _ = buf_1b.get_arrays()
    assert feats_1a[-1, 0] == 10.0
    assert feats_1b[-1, 0] == 20.0


# ── 3. Inference Engine Tests ────────────────────────────────────────────────
def test_inference_engine_prediction_contract():
    """Verify VideoInferenceEngine outputs on [2, 32, 16] normalized tensor."""
    settings = get_settings()
    engine = VideoInferenceEngine(
        model_path=settings.MODEL_PATH,
        config_path=settings.MODEL_CONFIG_PATH,
    )
    assert engine.model_loaded, "Model should be loaded from checkpoint"

    # [B=2, T=32, F=16]
    features = np.random.randn(2, 32, 16).astype(np.float32)
    mask = np.ones((2, 32), dtype=np.uint8)

    results = engine.predict_batch(features, mask)
    assert len(results) == 2

    for res in results:
        # Probabilities sum to ~1
        probs = list(res["classProbabilities"].values())
        assert abs(sum(probs) - 1.0) < 1e-3, f"Probabilities do not sum to 1: {sum(probs)}"

        # Finite output
        assert all(np.isfinite(p) for p in probs)
        assert np.isfinite(res["engagementScore"])

        # Score in [0, 100]
        assert 0.0 <= res["engagementScore"] <= 100.0

        # Predicted class = argmax probability
        expected_class = engine.LABELS[int(np.argmax(probs))]
        assert res["engagementLevel"] == expected_class

        # Confidence = max probability
        assert abs(res["confidence"] - max(probs)) < 1e-4

        # Expected value score calculation verification
        weights = [0.0, 33.3333, 66.6667, 100.0]
        expected_score = sum(p * w for p, w in zip(probs, weights))
        assert abs(res["engagementScore"] - round(expected_score, 2)) < 0.05


# ── 4. Failure Handling Tests ────────────────────────────────────────────────
def test_inference_engine_rejects_invalid_shapes():
    """Verify that invalid tensor shapes raise ValueError."""
    settings = get_settings()
    engine = VideoInferenceEngine(
        model_path=settings.MODEL_PATH,
        config_path=settings.MODEL_CONFIG_PATH,
    )
    # Wrong sequence length (T=20 instead of 32)
    bad_features = np.zeros((1, 20, 16), dtype=np.float32)
    bad_mask = np.ones((1, 20), dtype=np.uint8)

    with pytest.raises(ValueError, match="Expected input shape"):
        engine.predict_batch(bad_features, bad_mask)


def test_inference_engine_rejects_nan_inf():
    """Verify that NaN or Inf in features raises ValueError."""
    settings = get_settings()
    engine = VideoInferenceEngine(
        model_path=settings.MODEL_PATH,
        config_path=settings.MODEL_CONFIG_PATH,
    )
    nan_features = np.zeros((1, 32, 16), dtype=np.float32)
    nan_features[0, 0, 0] = np.nan
    mask = np.ones((1, 32), dtype=np.uint8)

    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.predict_batch(nan_features, mask)


def test_missing_face_all_frames_in_buffer():
    """Verify is_all_missing returns True when all frames in buffer have mask=0."""
    manager = ParticipantRollingBufferManager(capacity=32)

    for _ in range(32):
        manager.push_frame("meeting-test", "user-missing", None, face_detected=False)

    buf = manager.get_buffer("meeting-test", "user-missing")
    assert buf is not None
    assert buf.is_full()
    assert buf.is_all_missing()
