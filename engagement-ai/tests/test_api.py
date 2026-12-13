"""
test_api.py — API integration tests for the YoomX Video-Only Engagement AI FastAPI Service.
Tests all endpoints, state transitions, and the strict No-Fake rule.
"""
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_settings
from app.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    """Fixture providing an AsyncClient with FastAPI lifespan entered."""
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            yield ac


@pytest.mark.anyio
async def test_health_endpoint(client):
    """Verify /health reports healthy service and loaded Video Temporal Transformer."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["modelLoaded"] is True
    assert data["modelVersion"] == "1.0"
    assert data["schemaVersion"] == "2.0"
    assert data["serviceVersion"] == "2.0.0"
    assert data["featureDim"] == 16
    assert data["sequenceLength"] == 32
    assert data["numClasses"] == 4
    assert data["backend"] == "pytorch"


@pytest.mark.anyio
async def test_model_info_endpoint(client):
    """Verify /model-info returns 4-class Video Temporal Transformer metadata."""
    response = await client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["architecture"] == "VideoTemporalTransformer"
    assert data["parameters"] == 400644
    assert data["numClasses"] == 4
    assert data["classLabels"] == ["Very Low", "Low", "High", "Very High"]
    assert data["inputDims"]["features"] == [32, 16]
    assert data["inputDims"]["mask"] == [32]
    assert "E[score] =" in data["scoreFormula"]
    assert data["modelLoaded"] is True


@pytest.mark.anyio
async def test_predict_sequence_valid(client):
    """Verify /predict-sequence runs single normalization pass and returns valid 4-class prediction."""
    # Synthetic raw features: 32 frames of 16 features with face_present=1.0
    raw_sequence = [[0.0] * 15 + [1.0] for _ in range(32)]
    payload = {
        "meetingId": "meeting-seq-test",
        "sequences": [
            {
                "participantId": "user-seq-1",
                "features": raw_sequence,
                "mask": [1] * 32,
            }
        ],
    }

    response = await client.post("/predict-sequence", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["meetingId"] == "meeting-seq-test"
    assert len(data["predictions"]) == 1

    pred = data["predictions"][0]
    assert pred["participantId"] == "user-seq-1"
    assert pred["status"] in ("LIVE", "low_confidence")
    assert pred["engagementScore"] is not None
    assert 0.0 <= pred["engagementScore"] <= 100.0
    assert pred["engagementLevel"] in ("Very Low", "Low", "High", "Very High")
    assert pred["confidence"] is not None
    assert 0.0 <= pred["confidence"] <= 1.0

    probs = pred["classProbabilities"]
    assert probs is not None
    assert len(probs) == 4
    assert abs(sum(probs.values()) - 1.0) < 1e-3


@pytest.mark.anyio
async def test_predict_sequence_no_fake_rule_face_not_detected(client):
    """
    CRITICAL NO-FAKE RULE TEST:
    A sequence where sum(mask) == 0 MUST return status='FACE_NOT_DETECTED'
    with engagementScore=None, confidence=None, engagementLevel=None, classProbabilities=None.
    """
    raw_sequence = [[0.0] * 16 for _ in range(32)]
    payload = {
        "meetingId": "meeting-nofake-test",
        "sequences": [
            {
                "participantId": "user-missing-face",
                "features": raw_sequence,
                "mask": [0] * 32,
            }
        ],
    }

    response = await client.post("/predict-sequence", json=payload)
    assert response.status_code == 200
    data = response.json()
    pred = data["predictions"][0]

    assert pred["participantId"] == "user-missing-face"
    assert pred["status"] == "FACE_NOT_DETECTED"
    assert pred["engagementScore"] is None, "Engagement score must be null for FACE_NOT_DETECTED"
    assert pred["confidence"] is None, "Confidence must be null for FACE_NOT_DETECTED"
    assert pred["engagementLevel"] is None, "Engagement level must be null for FACE_NOT_DETECTED"
    assert pred["classProbabilities"] is None, "Probabilities must be null for FACE_NOT_DETECTED"


@pytest.mark.anyio
async def test_stream_frame_state_machine_processing_to_live(client):
    """
    Verify stream-frame state machine:
      Frames 1-31: status='PROCESSING', bufferFrames=count, score=null
      Frame 32: status='LIVE', bufferFrames=32, valid score computed
    """
    meeting_id = "meeting-stream-sm"
    participant_id = "user-stream-1"

    # Frame 1
    payload_1 = {
        "meetingId": meeting_id,
        "participantId": participant_id,
        "timestamp": 1001,
        "frame": {
            "headYaw": 0.0,
            "facePresent": 1.0,
        },
        "faceDetected": True,
    }
    res_1 = await client.post("/stream-frame", json=payload_1)
    assert res_1.status_code == 200
    pred_1 = res_1.json()["prediction"]
    assert pred_1["status"] == "PROCESSING"
    assert pred_1["bufferFrames"] == 1
    assert pred_1["engagementScore"] is None

    # Frames 2 to 31
    for i in range(2, 32):
        payload_i = {
            "meetingId": meeting_id,
            "participantId": participant_id,
            "timestamp": 1000 + i,
            "frame": {"headYaw": float(i), "facePresent": 1.0},
            "faceDetected": True,
        }
        res_i = await client.post("/stream-frame", json=payload_i)
        assert res_i.status_code == 200
        pred_i = res_i.json()["prediction"]
        assert pred_i["status"] == "PROCESSING"
        assert pred_i["bufferFrames"] == i
        assert pred_i["engagementScore"] is None

    # Frame 32 (Transition to LIVE)
    payload_32 = {
        "meetingId": meeting_id,
        "participantId": participant_id,
        "timestamp": 1032,
        "frame": {"headYaw": 32.0, "facePresent": 1.0},
        "faceDetected": True,
        "forceEval": True,
    }
    res_32 = await client.post("/stream-frame", json=payload_32)
    assert res_32.status_code == 200
    pred_32 = res_32.json()["prediction"]
    assert pred_32["status"] in ("LIVE", "low_confidence")
    assert pred_32["bufferFrames"] == 32
    assert pred_32["engagementScore"] is not None
    assert 0.0 <= pred_32["engagementScore"] <= 100.0


@pytest.mark.anyio
async def test_stream_frame_all_missing_faces(client):
    """Verify stream-frame transitions to FACE_NOT_DETECTED when 32/32 frames have faceDetected=False."""
    meeting_id = "meeting-stream-missing"
    participant_id = "user-stream-absent"

    for i in range(1, 33):
        payload = {
            "meetingId": meeting_id,
            "participantId": participant_id,
            "timestamp": 2000 + i,
            "frame": None,
            "faceDetected": False,
        }
        res = await client.post("/stream-frame", json=payload)
        assert res.status_code == 200

    # Frame 32 result
    pred_32 = res.json()["prediction"]
    assert pred_32["status"] == "FACE_NOT_DETECTED"
    assert pred_32["engagementScore"] is None
    assert pred_32["confidence"] is None


@pytest.mark.anyio
async def test_compatibility_predict_engagement(client):
    """Verify legacy /predict-engagement compatibility endpoint works without error."""
    payload = {
        "meetingId": "meeting-compat-1",
        "participants": [
            {
                "participantId": "user-compat-1",
                "timestamp": "2026-09-07T08:00:00Z",
                "video": {
                    "facePresent": 1.0,
                    "headYaw": 1.5,
                },
                "videoMask": 1,
                "audio": {"voiceActivity": 0.5},
                "audioMask": 1,
                "text": {"wordCount": 10},
                "textMask": 1,
            }
        ],
    }

    response = await client.post("/predict-engagement", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["meetingId"] == "meeting-compat-1"
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["participantId"] == "user-compat-1"
    assert data["predictions"][0]["status"] == "PROCESSING"  # 1 frame buffered
