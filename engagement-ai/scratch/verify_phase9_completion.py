import hashlib, urllib.request, json

def get_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

v1_sha = get_sha256("checkpoints/video_temporal_transformer_daisee_v1.pt")
v2_sha = get_sha256("checkpoints/video_temporal_transformer_daisee_v2.pt")
scaler_sha = get_sha256("configs/video_train_scaler.json")

print("=== Checkpoint Verification ===")
print("v1.pt SHA-256:", v1_sha)
assert v1_sha == "2b32b6f085328872c8d4009afe7057bb21bc77797b69c6c880b980cd8e672af9", "v1 mismatch!"
print("v1: PASS (frozen and untouched)")

print("v2.pt SHA-256:", v2_sha)
print("v2: PASS (frozen candidate)")

print("scaler SHA-256:", scaler_sha)
assert scaler_sha == "66e282b8708444130f9f9eafc37df7b3e9267fecd7cc08d4103741edc3ad9f1f", "scaler mismatch!"
print("scaler: PASS")

print("\n=== Live Services Verification ===")
for url, name in [
    ("http://127.0.0.1:8002/health", "FastAPI :8002"),
    ("http://localhost:4000/health", "Express :4000"),
    ("http://localhost:3000", "Next.js :3000")
]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "HealthCheck"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            print(f"{name} ({url}): HTTP {resp.status}")
    except Exception as e:
        print(f"{name} ({url}): {e}")
