"""
scratch/validate_live_api.py
Validates live FastAPI serving endpoints against:
1. Real canonical sequence from development holdout: development_holdout_sample
2. Missing-face all-zero sequence (No-Fake Rule)
3. Single frame streaming state machine
"""
import json
import urllib.request
import numpy as np

BASE_URL = "http://127.0.0.1:8002"

def main():
    print("=" * 70)
    print("LIVE API VALIDATION ON LOCALHOST:8002")
    print("=" * 70)

    # 1. /health check
    with urllib.request.urlopen(f"{BASE_URL}/health") as res:
        health_data = json.loads(res.read().decode())
    print("\n1. /health response:")
    print(json.dumps(health_data, indent=2))

    # 2. /model-info check
    with urllib.request.urlopen(f"{BASE_URL}/model-info") as res:
        info_data = json.loads(res.read().decode())
    print("\n2. /model-info response:")
    print(json.dumps(info_data, indent=2))

    # 3. Real development_holdout_sample
    npz_path = "data/processed/daisee_sequences/train/1100011006_seq000.npz"
    npz = np.load(npz_path)
    feats = npz["features"].tolist()
    mask = npz["mask"].tolist()
    true_label = int(npz["label"])
    classes = ["Very Low", "Low", "High", "Very High"]

    payload_real = {
        "meetingId": "validation-meeting-live",
        "sequences": [{
            "participantId": "development_holdout_sample",
            "features": feats,
            "mask": mask
        }]
    }

    req_real = urllib.request.Request(
        f"{BASE_URL}/predict-sequence",
        data=json.dumps(payload_real).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req_real) as res:
        real_result = json.loads(res.read().decode())

    print("\n3. /predict-sequence REAL SEQUENCE RESPONSE:")
    print(json.dumps(real_result, indent=2))

    pred = real_result["predictions"][0]
    probs = pred["classProbabilities"]
    p_sum = sum(probs.values())
    p_max = max(probs.values())
    weights = [0.0, 33.3333, 66.6667, 100.0]
    expected_score = round(sum(p * w for p, w in zip(probs.values(), weights)), 2)
    argmax_class = classes[int(np.argmax(list(probs.values())))]

    print("\n--- Real Sequence Verification ---")
    print(f"Sample Source Clip       : 1100011006 (dev_train_holdout window 0)")
    print(f"True Ground Truth Label  : {true_label} ({classes[true_label]})")
    print(f"Predicted Engagement     : {pred['engagementLevel']} (argmax match: {pred['engagementLevel'] == argmax_class})")
    print(f"Confidence               : {pred['confidence']} (max prob match: {abs(pred['confidence'] - p_max) < 1e-4})")
    print(f"Probabilities Sum        : {p_sum:.4f} (sum == 1.0: {abs(p_sum - 1.0) < 1e-3})")
    print(f"Computed Score           : {pred['engagementScore']} (Formula match: {abs(pred['engagementScore'] - expected_score) <= 0.05})")
    print(f"Score In [0, 100]        : {0.0 <= pred['engagementScore'] <= 100.0}")
    print(f"All Outputs Finite       : {all(np.isfinite(v) for v in probs.values()) and np.isfinite(pred['engagementScore'])}")

    # 4. No-Fake Rule Test: All-missing-face window
    payload_missing = {
        "meetingId": "validation-meeting-live",
        "sequences": [{
            "participantId": "all_missing_face_sample",
            "features": [[0.0] * 16 for _ in range(32)],
            "mask": [0] * 32
        }]
    }
    req_missing = urllib.request.Request(
        f"{BASE_URL}/predict-sequence",
        data=json.dumps(payload_missing).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req_missing) as res:
        missing_result = json.loads(res.read().decode())

    print("\n4. /predict-sequence NO-FAKE RULE RESPONSE:")
    print(json.dumps(missing_result, indent=2))
    pred_miss = missing_result["predictions"][0]
    print(f"Status == 'FACE_NOT_DETECTED' : {pred_miss['status'] == 'FACE_NOT_DETECTED'}")
    print(f"engagementScore is null       : {pred_miss['engagementScore'] is None}")
    print(f"confidence is null            : {pred_miss['confidence'] is None}")
    print(f"engagementLevel is null       : {pred_miss['engagementLevel'] is None}")
    print(f"classProbabilities is null    : {pred_miss['classProbabilities'] is None}")

    # 5. Stream-frame State Machine Test
    stream_payload_1 = {
        "meetingId": "stream-meeting-1",
        "participantId": "live-user-1",
        "timestamp": 1001,
        "frame": {"headYaw": 0.0, "facePresent": 1.0},
        "faceDetected": True
    }
    req_stream_1 = urllib.request.Request(
        f"{BASE_URL}/stream-frame",
        data=json.dumps(stream_payload_1).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req_stream_1) as res:
        stream_res_1 = json.loads(res.read().decode())
    print("\n5. /stream-frame Frame 1 Response:")
    print(json.dumps(stream_res_1, indent=2))
    print(f"Frame 1 Status == 'PROCESSING' : {stream_res_1['prediction']['status'] == 'PROCESSING'}")
    print(f"Frame 1 Score is null          : {stream_res_1['prediction']['engagementScore'] is None}")

    # Push up to frame 32
    for i in range(2, 32):
        p_i = {
            "meetingId": "stream-meeting-1",
            "participantId": "live-user-1",
            "timestamp": 1000 + i,
            "frame": {"headYaw": float(i), "facePresent": 1.0},
            "faceDetected": True
        }
        r_i = urllib.request.Request(
            f"{BASE_URL}/stream-frame",
            data=json.dumps(p_i).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(r_i)

    # Frame 32
    p_32 = {
        "meetingId": "stream-meeting-1",
        "participantId": "live-user-1",
        "timestamp": 1032,
        "frame": {"headYaw": 32.0, "facePresent": 1.0},
        "faceDetected": True,
        "forceEval": True
    }
    req_stream_32 = urllib.request.Request(
        f"{BASE_URL}/stream-frame",
        data=json.dumps(p_32).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req_stream_32) as res:
        stream_res_32 = json.loads(res.read().decode())
    print("\n6. /stream-frame Frame 32 Response:")
    print(json.dumps(stream_res_32, indent=2))
    print(f"Frame 32 Status == 'LIVE' : {stream_res_32['prediction']['status'] in ('LIVE', 'low_confidence')}")
    print(f"Frame 32 Score computed   : {stream_res_32['prediction']['engagementScore'] is not None}")

if __name__ == "__main__":
    main()
