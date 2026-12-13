"""
extract_daisee_sequences.py
===========================
CANONICAL DAiSEE Video Sequence Extractor — Video-Only Pipeline v2.0

Converts real DAiSEE video files into canonical [32, F] temporal sequences
with uint8 attention masks and official 4-class engagement labels.

Pipeline:
    DAiSEE real video
    -> OpenCV (read frames chronologically at 8 FPS)
    -> MediaPipe FaceMesh (per-frame landmark extraction)
    -> CanonicalFrameFeature [F=16] per frame
    -> Sliding-window sequences [32, 16]
    -> attention mask [32] (1=valid face, 0=missing face)
    -> saved as NPZ: features[32,16] mask[32] label{0,1,2,3}

NPZ CONTRACT (per sequence file):
    features  : float32[32, 16]
    mask      : uint8[32]
    label     : int64 scalar in {0, 1, 2, 3}
    clip_id   : str
    subject_id: str
    window_idx: int
    split     : str
    fps       : int (8)
    schema_version: str ('2.0')

CANONICAL FEATURE ORDERING (F=16):
    0  head_yaw          (degrees, solvePnP)
    1  head_pitch        (degrees, solvePnP)
    2  head_roll         (degrees, solvePnP)
    3  eye_aspect_ratio_left   (EAR, [0,1])
    4  eye_aspect_ratio_right  (EAR, [0,1])
    5  mouth_aspect_ratio      ([0,1])
    6  approx_gaze_x    (uncalibrated [-1,1])
    7  approx_gaze_y    (uncalibrated [-1,1])
    8  eyebrow_raise_left   (ratio)
    9  eyebrow_raise_right  (ratio)
    10 face_centroid_x  ([0,1])
    11 face_centroid_y  ([0,1])
    12 face_bbox_area   ([0,1])
    13 landmark_motion  (L2 displacement from prev frame)
    14 face_quality     (geometric heuristic, NOT confidence)
    15 face_present     (binary {0,1})

MISSING FACE POLICY:
    features = deterministic zero vector [0.0] * 16
    mask     = 0
    DO NOT: random fill, brightness-based fallback, copy previous frame, interpolation

Usage:
    python preprocessing/extract_daisee_sequences.py \\
        --splits train \\
        --max-videos 10 \\
        --smoke-test

    python preprocessing/extract_daisee_sequences.py \\
        --splits train validation test \\
        --resume \\
        --skip-existing

    python preprocessing/extract_daisee_sequences.py --validate-only
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (canonical — do not change without updating video_model_config.json)
# ---------------------------------------------------------------------------
DAISEE_ROOT   = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE")
DATASET_ROOT  = DAISEE_ROOT / "DataSet"
LABELS_ROOT   = DAISEE_ROOT / "Labels"

# Output goes to a SEPARATE directory — does NOT overwrite the old 136-dim NPZs
OUT_BASE = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\daisee_sequences")

SPLITS_DIR = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\splits")
CONFIGS_DIR = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\configs")

LABEL_FILES = {
    "train":      LABELS_ROOT / "TrainLabels.csv",
    "validation": LABELS_ROOT / "ValidationLabels.csv",
    "test":       LABELS_ROOT / "TestLabels.csv",
}

SPLIT_VIDEO_DIRS = {
    "train":      DATASET_ROOT / "Train",
    "validation": DATASET_ROOT / "Validation",
    "test":       DATASET_ROOT / "Test",
}

# ---------------------------------------------------------------------------
# Canonical pipeline constants — must match video_feature_schema.json
# ---------------------------------------------------------------------------
SCHEMA_VERSION   = "2.0"
FEATURE_DIM      = 16          # F
SEQUENCE_LENGTH  = 32          # T
TARGET_FPS       = 8           # frames per second to sample
STRIDE_FRAMES    = 16          # 50% overlap (16 frames = 2 seconds at 8 FPS)

FEATURE_NAMES = [
    "head_yaw", "head_pitch", "head_roll",
    "eye_aspect_ratio_left", "eye_aspect_ratio_right",
    "mouth_aspect_ratio",
    "approx_gaze_x", "approx_gaze_y",
    "eyebrow_raise_left", "eyebrow_raise_right",
    "face_centroid_x", "face_centroid_y", "face_bbox_area",
    "landmark_motion",
    "face_quality",   # geometric heuristic — NOT confidence
    "face_present",
]

assert len(FEATURE_NAMES) == FEATURE_DIM, f"Feature name count mismatch: {len(FEATURE_NAMES)} != {FEATURE_DIM}"

# ---------------------------------------------------------------------------
# MediaPipe landmark indices — must be identical to browser FaceMesh.js
# ---------------------------------------------------------------------------
IDX_NOSE          = 1
IDX_CHIN          = 152
IDX_LEFT_EYE_OUT  = 33
IDX_RIGHT_EYE_OUT = 263
IDX_LEFT_MOUTH    = 61
IDX_RIGHT_MOUTH   = 291
IDX_LEFT_EYE_IN   = 133
IDX_RIGHT_EYE_IN  = 362
IDX_LEFT_UP       = 159
IDX_LEFT_LOW      = 145
IDX_RIGHT_UP      = 386
IDX_RIGHT_LOW     = 374
IDX_LEFT_BROW     = 70
IDX_RIGHT_BROW    = 300
IDX_MOUTH_UP      = 13
IDX_MOUTH_LO      = 14
LEFT_IRIS         = list(range(468, 473))   # requires refine_landmarks=True
RIGHT_IRIS        = list(range(473, 478))

# Landmark subset for motion tracking (stable, semantically meaningful subset)
MOTION_LANDMARKS  = [1, 33, 61, 133, 152, 263, 291, 362, 13, 14, 159, 145, 386, 374]

# Generic 3D face model for solvePnP (mm) — standard OpenCV convention
_FACE_3D = np.array([
    [0.0,    0.0,    0.0   ],  # nose tip    -> lm[1]
    [0.0,  -330.0,  -65.0 ],  # chin        -> lm[152]
    [-225.0, 170.0, -135.0],  # left eye    -> lm[33]
    [ 225.0, 170.0, -135.0],  # right eye   -> lm[263]
    [-150.0,-150.0, -125.0],  # left mouth  -> lm[61]
    [ 150.0,-150.0, -125.0],  # right mouth -> lm[291]
], dtype=np.float64)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("extract_daisee_sequences")


# ===========================================================================
# Per-frame canonical feature extraction
# ===========================================================================

def _lm_xy(lm, idx, w: int, h: int) -> np.ndarray:
    p = lm[idx]
    return np.array([p.x * w, p.y * h], dtype=np.float64)


def _head_pose_pnp(lm, w: int, h: int) -> Tuple[float, float, float]:
    """Return (yaw, pitch, roll) in degrees using solvePnP.
    Returns (0.0, 0.0, 0.0) on failure — caller sets mask=0 separately.

    NOTE: Rodrigues decomposition can produce roll ≈ ±180° for frontal faces
    due to gimbal flip (equivalent rotation, wrong branch). We normalize roll
    to [-90°, 90°] by shifting ±180° when |roll| > 90°. This is a standard,
    deterministic correction applied consistently offline and online.
    """
    image_pts = np.array([
        _lm_xy(lm, IDX_NOSE,          w, h),
        _lm_xy(lm, IDX_CHIN,          w, h),
        _lm_xy(lm, IDX_LEFT_EYE_OUT,  w, h),
        _lm_xy(lm, IDX_RIGHT_EYE_OUT, w, h),
        _lm_xy(lm, IDX_LEFT_MOUTH,    w, h),
        _lm_xy(lm, IDX_RIGHT_MOUTH,   w, h),
    ], dtype=np.float64)

    focal = float(w)
    cam   = np.array([[focal, 0, w/2.0], [0, focal, h/2.0], [0, 0, 1]], dtype=np.float64)
    dist  = np.zeros((4, 1))

    ok, rvec, _ = cv2.solvePnP(_FACE_3D, image_pts, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0

    rot, _ = cv2.Rodrigues(rvec)
    sy    = math.sqrt(rot[0, 0]**2 + rot[1, 0]**2)
    pitch = math.degrees(math.atan2(-rot[2, 0], sy))
    yaw   = math.degrees(math.atan2(rot[1, 0],  rot[0, 0]))
    roll  = math.degrees(math.atan2(rot[2, 1],  rot[2, 2]))

    # Normalize roll to [-90, 90] — gimbal-flip correction
    if roll > 90.0:
        roll -= 180.0
    elif roll < -90.0:
        roll += 180.0

    # Normalize yaw to [-90, 90] — solvePnP branch-flip correction
    if yaw > 90.0:
        yaw -= 180.0
    elif yaw < -90.0:
        yaw += 180.0

    return float(yaw), float(pitch), float(roll)


def _ear(lm, outer_i: int, inner_i: int, upper_i: int, lower_i: int) -> float:
    """Eye Aspect Ratio."""
    horiz = abs(lm[outer_i].x - lm[inner_i].x) + 1e-6
    vert  = abs(lm[upper_i].y - lm[lower_i].y)
    return float(np.clip(vert / horiz, 0.0, 1.0))


def _approx_gaze(lm) -> Tuple[float, float]:
    """Uncalibrated gaze from iris landmarks. Requires refine_landmarks=True (478 lm)."""
    if len(lm) < 478:
        return 0.0, 0.0

    def one_eye(outer_i, inner_i, iris_ids):
        outer = np.array([lm[outer_i].x, lm[outer_i].y])
        inner = np.array([lm[inner_i].x, lm[inner_i].y])
        iris  = np.mean([[lm[i].x, lm[i].y] for i in iris_ids], axis=0)
        mid   = 0.5 * (outer + inner)
        width = np.linalg.norm(inner - outer) + 1e-6
        height= abs(outer[1] - inner[1]) + width * 0.35
        gx    = (iris[0] - mid[0]) / width
        gy    = (iris[1] - mid[1]) / (height + 1e-6)
        return gx, gy

    lx, ly = one_eye(IDX_LEFT_EYE_OUT,  IDX_LEFT_EYE_IN,  LEFT_IRIS)
    rx, ry = one_eye(IDX_RIGHT_EYE_OUT, IDX_RIGHT_EYE_IN, RIGHT_IRIS)
    gx = float(np.clip(0.5 * (lx + rx), -1.0, 1.0))
    gy = float(np.clip(0.5 * (ly + ry), -1.0, 1.0))
    return gx, gy


def extract_frame_features(
    frame_bgr: np.ndarray,
    face_mesh,
    prev_motion_vec: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Extract canonical F=16 feature vector from one BGR frame.

    Returns:
        feat_vec  : float32[16] — zero vector if no face
        mask_val  : uint8[1]   — 1 if face detected, 0 otherwise
        motion_vec: float32[42] for next frame's motion, or None if no face
    """
    ZERO = np.zeros(FEATURE_DIM, dtype=np.float32)
    MASK_ABSENT = np.array([0], dtype=np.uint8)
    MASK_PRESENT = np.array([1], dtype=np.uint8)

    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return ZERO, MASK_ABSENT, prev_motion_vec  # keep prev_motion_vec for next-frame continuity

    lm = result.multi_face_landmarks[0].landmark

    # --- Bounding box ---
    xs = np.array([p.x for p in lm], dtype=np.float64)
    ys = np.array([p.y for p in lm], dtype=np.float64)
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    bw = max(x1 - x0, 1e-6)
    bh = max(y1 - y0, 1e-6)

    # --- [0-2] Head pose ---
    yaw, pitch, roll = _head_pose_pnp(lm, w, h)

    # --- [3-4] EAR ---
    ear_l = _ear(lm, IDX_LEFT_EYE_OUT,  IDX_LEFT_EYE_IN,  IDX_LEFT_UP,  IDX_LEFT_LOW)
    ear_r = _ear(lm, IDX_RIGHT_EYE_OUT, IDX_RIGHT_EYE_IN, IDX_RIGHT_UP, IDX_RIGHT_LOW)

    # --- [5] Mouth aspect ratio ---
    mouth_ar = float(np.clip(abs(lm[IDX_MOUTH_UP].y - lm[IDX_MOUTH_LO].y) / (bw + 1e-6) * 8.0, 0.0, 1.0))

    # --- [6-7] Approx gaze ---
    gaze_x, gaze_y = _approx_gaze(lm)

    # --- [8-9] Eyebrow raise ---
    inter_eye = float(np.hypot(lm[IDX_LEFT_EYE_OUT].x  - lm[IDX_RIGHT_EYE_OUT].x,
                               lm[IDX_LEFT_EYE_OUT].y  - lm[IDX_RIGHT_EYE_OUT].y)) + 1e-6
    brow_l = float(abs(lm[IDX_LEFT_BROW].y  - lm[IDX_LEFT_UP].y)  / inter_eye)
    brow_r = float(abs(lm[IDX_RIGHT_BROW].y - lm[IDX_RIGHT_UP].y) / inter_eye)

    # --- [10-12] Face centroid and area ---
    cx   = float(0.5 * (x0 + x1))
    cy   = float(0.5 * (y0 + y1))
    area = float(np.clip(bw * bh, 0.0, 1.0))

    # --- [13] Landmark motion ---
    cur_motion_vec = np.array(
        [[lm[i].x, lm[i].y, lm[i].z] for i in MOTION_LANDMARKS],
        dtype=np.float32,
    ).reshape(-1)  # shape (42,)

    if prev_motion_vec is None:
        motion = 0.0  # first valid frame
    else:
        motion = float(np.linalg.norm(cur_motion_vec.astype(np.float64) - prev_motion_vec.astype(np.float64)))

    # --- [14] Face quality (geometric heuristic — NOT confidence) ---
    in_frame = float(np.mean((xs >= 0) & (xs <= 1) & (ys >= 0) & (ys <= 1)))

    # --- [15] Face present ---
    face_pres = 1.0

    # Assemble in canonical order (indices 0–15)
    feat_vec = np.array([
        yaw, pitch, roll,                  # 0, 1, 2
        ear_l, ear_r,                      # 3, 4
        mouth_ar,                          # 5
        gaze_x, gaze_y,                    # 6, 7
        brow_l, brow_r,                    # 8, 9
        cx, cy, area,                      # 10, 11, 12
        motion,                            # 13
        in_frame,                          # 14 face_quality
        face_pres,                         # 15 face_present
    ], dtype=np.float32)

    assert feat_vec.shape == (FEATURE_DIM,), f"Feature vector shape mismatch: {feat_vec.shape}"
    return feat_vec, MASK_PRESENT, cur_motion_vec


# ===========================================================================
# Video sampling and sequence construction
# ===========================================================================

def sample_video_at_fps(
    video_path: str,
    target_fps: int = TARGET_FPS,
    face_mesh = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    """
    Read a video chronologically, sample at target_fps, extract features.

    Returns:
        frame_features : list of float32[16] — one per sampled frame
        frame_masks    : list of uint8[1]
        n_source_frames: total frames read from video
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if src_fps <= 1e-3:
        src_fps = 30.0  # conservative fallback if metadata missing

    keep_every = max(int(round(src_fps / target_fps)), 1)
    n_source = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frame_features: List[np.ndarray] = []
    frame_masks:    List[np.ndarray] = []
    prev_motion_vec: Optional[np.ndarray] = None

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % keep_every == 0:
            # Resize wide frames for speed (MediaPipe is accurate on smaller images)
            if frame_bgr.shape[1] > 480:
                scale = 480.0 / frame_bgr.shape[1]
                frame_bgr = cv2.resize(
                    frame_bgr,
                    (480, max(int(frame_bgr.shape[0] * scale), 1)),
                    interpolation=cv2.INTER_AREA,
                )
            feat, mask, prev_motion_vec = extract_frame_features(
                frame_bgr, face_mesh, prev_motion_vec
            )
            frame_features.append(feat)
            frame_masks.append(mask)
        frame_idx += 1

    cap.release()
    return frame_features, frame_masks, n_source


def build_windows(
    frame_features: List[np.ndarray],
    frame_masks:    List[np.ndarray],
    seq_len:        int = SEQUENCE_LENGTH,
    stride:         int = STRIDE_FRAMES,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Produce sliding-window sequences from a chronologically-ordered frame list.

    Window start positions: 0, stride, 2*stride, ...
    Each window is exactly seq_len frames (zero-padded at end if needed).
    Padding uses zero features + mask=0 (consistent with missing-face policy).

    Returns list of (features[seq_len, F], mask[seq_len]) tuples.
    """
    n = len(frame_features)
    if n == 0:
        return []

    windows = []
    start = 0
    while start < n:
        end = start + seq_len
        # Slice this window
        slice_feats = frame_features[start:end]
        slice_masks = frame_masks[start:end]

        # Pad if window shorter than seq_len (last window near end of video)
        pad_len = seq_len - len(slice_feats)
        if pad_len > 0:
            slice_feats = slice_feats + [np.zeros(FEATURE_DIM, dtype=np.float32)] * pad_len
            slice_masks = slice_masks + [np.array([0], dtype=np.uint8)]            * pad_len

        feat_arr = np.stack(slice_feats, axis=0).astype(np.float32)  # (32, 16)
        mask_arr = np.concatenate(slice_masks).astype(np.uint8)       # (32,)

        windows.append((feat_arr, mask_arr))
        start += stride

    return windows


# ===========================================================================
# Validation (loud failures on contract violations)
# ===========================================================================

def validate_sequence(features: np.ndarray, mask: np.ndarray, label: int, path: str) -> None:
    """Raise ValueError with a clear message on any contract violation."""
    errors = []

    if features.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
        errors.append(f"features.shape={features.shape}, expected ({SEQUENCE_LENGTH},{FEATURE_DIM})")
    if mask.shape != (SEQUENCE_LENGTH,):
        errors.append(f"mask.shape={mask.shape}, expected ({SEQUENCE_LENGTH},)")
    if label not in (0, 1, 2, 3):
        errors.append(f"label={label} not in {{0,1,2,3}}")
    if np.any(np.isnan(features)):
        nan_loc = np.argwhere(np.isnan(features))
        errors.append(f"NaN at positions {nan_loc[:5].tolist()} (showing first 5)")
    if np.any(np.isinf(features)):
        inf_loc = np.argwhere(np.isinf(features))
        errors.append(f"Inf at positions {inf_loc[:5].tolist()} (showing first 5)")
    if features.dtype != np.float32:
        errors.append(f"features.dtype={features.dtype}, expected float32")
    if mask.dtype not in (np.uint8, bool):
        errors.append(f"mask.dtype={mask.dtype}, expected uint8 or bool")

    if errors:
        msg = f"[VALIDATION FAIL] {path}:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(msg)


# ===========================================================================
# NPZ I/O
# ===========================================================================

def save_sequence_npz(
    out_path: Path,
    features: np.ndarray,
    mask:     np.ndarray,
    label:    int,
    clip_id:  str,
    subject_id: str,
    window_idx: int,
    split:    str,
) -> None:
    """Save canonical sequence NPZ. Validates before saving."""
    validate_sequence(features, mask, label, str(out_path))
    np.savez_compressed(
        str(out_path),
        features      = features,                        # float32[32,16]
        mask          = mask,                            # uint8[32]
        label         = np.int64(label),                 # scalar
        clip_id       = np.bytes_(clip_id),
        subject_id    = np.bytes_(subject_id),
        window_idx    = np.int64(window_idx),
        split         = np.bytes_(split),
        fps           = np.int64(TARGET_FPS),
        schema_version= np.bytes_(SCHEMA_VERSION),
        feature_dim   = np.int64(FEATURE_DIM),
        sequence_length= np.int64(SEQUENCE_LENGTH),
    )


def is_valid_canonical_npz(path: Path) -> bool:
    """
    Check whether an existing NPZ is a valid canonical v2.0 sequence.
    Returns False if the file is old-format (e.g. 136-dim) or corrupt.
    Does NOT silently repair — caller decides what to do.
    """
    try:
        data = np.load(str(path), allow_pickle=False)
        if "features" not in data or "mask" not in data or "label" not in data:
            return False
        f = data["features"]
        m = data["mask"]
        if f.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
            return False
        if m.shape != (SEQUENCE_LENGTH,):
            return False
        if np.any(np.isnan(f)) or np.any(np.isinf(f)):
            return False
        label = int(data["label"])
        if label not in (0, 1, 2, 3):
            return False
        return True
    except Exception:
        return False


# ===========================================================================
# Dataset index helpers
# ===========================================================================

def _norm_clip_id(value: str) -> str:
    s = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".avi", ".mp4", ".mkv"):
        if s.lower().endswith(ext):
            s = s[:-len(ext)]
    return s


def load_label_csv(split: str) -> Optional[pd.DataFrame]:
    path = LABEL_FILES[split]
    if not path.exists():
        log.warning(f"[{split}] Label file not found: {path}")
        return None
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["clip_id"] = df["ClipID"].map(_norm_clip_id)
    return df


def build_video_index(split: str) -> Dict[str, Path]:
    split_dir = SPLIT_VIDEO_DIRS[split]
    if not split_dir.exists():
        log.warning(f"[{split}] Video directory not found: {split_dir}")
        return {}
    index: Dict[str, Path] = {}
    for ext in ("*.avi", "*.mp4", "*.mkv"):
        for p in split_dir.rglob(ext):
            index[_norm_clip_id(p.name)] = p
    return index


def participant_from_path(video_path: Path, clip_id: str) -> str:
    parts = video_path.parts
    for i, part in enumerate(parts):
        if part in ("Train", "Test", "Validation", "train", "test", "validation"):
            if i + 1 < len(parts):
                return parts[i + 1]
    return clip_id[:6]


# ===========================================================================
# Check for participant/split leakage
# ===========================================================================

def check_participant_leakage(manifest: List[dict]) -> None:
    """
    Verify that no participant_id appears in more than one split.
    Raises ValueError loudly if leakage is detected.
    """
    pid_to_splits: Dict[str, set] = {}
    for entry in manifest:
        pid = entry.get("subject_id", "")
        split = entry.get("split", "")
        if pid:
            pid_to_splits.setdefault(pid, set()).add(split)

    leaked = {pid: splits for pid, splits in pid_to_splits.items() if len(splits) > 1}
    if leaked:
        msg = (
            f"[PARTICIPANT LEAKAGE DETECTED] {len(leaked)} subject(s) appear in multiple splits:\n"
            + "\n".join(f"  {pid}: {sorted(splits)}" for pid, splits in list(leaked.items())[:10])
        )
        raise ValueError(msg)
    log.info(f"[LEAKAGE CHECK] No participant leakage detected ({len(pid_to_splits)} unique subjects).")


# ===========================================================================
# Worker functions for multiprocessing
# ===========================================================================

_worker_face_mesh = None

def _init_worker():
    global _worker_face_mesh
    import mediapipe as mp
    _worker_face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,       # per-frame — deterministic
        max_num_faces=1,
        refine_landmarks=True,        # required for iris landmarks (468-477)
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )

def _process_video_task(task: dict) -> Tuple[List[dict], str]:
    global _worker_face_mesh
    clip_id = task["clip_id"]
    label = task["label"]
    video_path = task["video_path"]
    subject_id = task["subject_id"]
    split = task["split"]
    out_dir = Path(task["out_dir"])
    skip_existing = task["skip_existing"]

    if label not in (0, 1, 2, 3):
        return ([{"clip_id": clip_id, "split": split, "label": label, "status": "error_invalid_label", "n_sequences": 0}], "failed")

    existing_seqs = sorted(out_dir.glob(f"{clip_id}_seq*.npz"))
    if skip_existing and existing_seqs:
        all_valid = all(is_valid_canonical_npz(p) for p in existing_seqs)
        if all_valid:
            items = []
            for p in existing_seqs:
                idx = int(p.stem.split("_seq")[-1])
                items.append({
                    "clip_id": clip_id, "subject_id": subject_id, "split": split,
                    "label": label, "window_idx": idx, "npz": str(p),
                    "status": "skipped_existing", "n_sequences": len(existing_seqs),
                })
            return (items, "skipped")

    try:
        frame_features, frame_masks, n_src_frames = sample_video_at_fps(
            str(video_path), target_fps=TARGET_FPS, face_mesh=_worker_face_mesh
        )
    except Exception as e:
        return ([{"clip_id": clip_id, "split": split, "label": label, "status": f"error_read: {e}", "n_sequences": 0}], "failed")

    n_sampled = len(frame_features)
    n_valid   = sum(int(m[0]) for m in frame_masks)

    if n_sampled == 0:
        return ([{"clip_id": clip_id, "split": split, "label": label, "status": "error_no_frames", "n_sequences": 0}], "failed")

    windows = build_windows(frame_features, frame_masks, SEQUENCE_LENGTH, STRIDE_FRAMES)
    if not windows:
        return ([{"clip_id": clip_id, "split": split, "label": label, "status": "error_no_windows", "n_sequences": 0}], "failed")

    items = []
    for w_idx, (feat_arr, mask_arr) in enumerate(windows):
        out_path = out_dir / f"{clip_id}_seq{w_idx:03d}.npz"
        save_sequence_npz(
            out_path, feat_arr, mask_arr, label,
            clip_id=clip_id, subject_id=subject_id,
            window_idx=w_idx, split=split,
        )
        items.append({
            "clip_id": clip_id, "subject_id": subject_id, "split": split,
            "label": label, "window_idx": w_idx,
            "npz": str(out_path), "status": "ok",
            "n_sequences": len(windows),
            "n_sampled_frames": n_sampled,
            "n_valid_frames": n_valid,
        })
    status = "no_face" if n_valid == 0 else "ok"
    return (items, status)


# ===========================================================================
# Main processing function for one split
# ===========================================================================

def process_split(
    split: str,
    skip_existing: bool = True,
    max_videos: Optional[int] = None,
    smoke_test: bool = False,
    num_workers: int = 1,
) -> List[dict]:
    """
    Process all videos in one split. Returns a manifest list.
    """
    import mediapipe as mp

    log.info(f"{'='*70}")
    log.info(f"[{split.upper()}] Starting sequence extraction (workers={num_workers})")
    log.info(f"{'='*70}")

    # --- Load labels ---
    df = load_label_csv(split)
    if df is None:
        log.warning(f"[{split}] No label CSV found — skipping.")
        return []
    log.info(f"[{split}] Labels loaded: {len(df)} rows")

    # --- Build video index ---
    vid_index = build_video_index(split)
    log.info(f"[{split}] Videos found on disk: {len(vid_index)}")

    # --- Audit availability ---
    available   = [r["clip_id"] for _, r in df.iterrows() if r["clip_id"] in vid_index]
    missing_vids= [r["clip_id"] for _, r in df.iterrows() if r["clip_id"] not in vid_index]
    log.info(f"[{split}] Available (labeled+video): {len(available)}")
    log.info(f"[{split}] Missing videos (labeled but no file): {len(missing_vids)}")
    if missing_vids[:3]:
        log.info(f"[{split}] Missing examples (first 3): {missing_vids[:3]}")

    # --- Prepare output dir ---
    out_dir = OUT_BASE / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Limit for smoke test / max-videos ---
    rows_to_process = [row for _, row in df.iterrows() if row["clip_id"] in vid_index]
    if max_videos:
        rows_to_process = rows_to_process[:max_videos]

    manifest = []
    n_ok      = 0
    n_skipped = 0
    n_failed  = 0
    n_no_face = 0

    if num_workers > 1 and not smoke_test:
        import multiprocessing as mp_proc
        tasks = [
            {
                "clip_id": row["clip_id"],
                "label": int(row["Engagement"]),
                "video_path": str(vid_index[row["clip_id"]]),
                "subject_id": participant_from_path(vid_index[row["clip_id"]], row["clip_id"]),
                "split": split,
                "out_dir": str(out_dir),
                "skip_existing": skip_existing,
            }
            for row in rows_to_process
        ]
        log.info(f"[{split}] Dispatching {len(tasks):,} tasks across {num_workers} parallel workers...")
        with mp_proc.Pool(num_workers, initializer=_init_worker) as pool:
            for idx, (res_items, res_status) in enumerate(pool.imap_unordered(_process_video_task, tasks, chunksize=2), 1):
                manifest.extend(res_items)
                if res_status == "ok":
                    n_ok += 1
                elif res_status == "skipped":
                    n_skipped += 1
                elif res_status == "no_face":
                    n_no_face += 1
                    n_ok += 1
                else:
                    n_failed += 1
                if idx % 100 == 0 or idx == len(tasks):
                    log.info(f"[{split}] Progress: {idx:,}/{len(tasks):,} ({idx/len(tasks)*100:.1f}%) | ok={n_ok} skipped={n_skipped} failed={n_failed}")
    else:
        # Sequential processing
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,       # per-frame — deterministic
            max_num_faces=1,
            refine_landmarks=True,        # required for iris landmarks (468-477)
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        try:
            for row_idx, row in enumerate(rows_to_process):
                task = {
                    "clip_id": row["clip_id"],
                    "label": int(row["Engagement"]),
                    "video_path": str(vid_index[row["clip_id"]]),
                    "subject_id": participant_from_path(vid_index[row["clip_id"]], row["clip_id"]),
                    "split": split,
                    "out_dir": str(out_dir),
                    "skip_existing": skip_existing,
                }
                # Use global reference for helper
                global _worker_face_mesh
                _worker_face_mesh = face_mesh
                res_items, res_status = _process_video_task(task)
                manifest.extend(res_items)
                if res_status == "ok":
                    n_ok += 1
                elif res_status == "skipped":
                    n_skipped += 1
                elif res_status == "no_face":
                    n_no_face += 1
                    n_ok += 1
                else:
                    n_failed += 1

                if smoke_test and row_idx % 1 == 0:
                    log.info(
                        f"[{split}] [{row_idx+1}/{len(rows_to_process)}] {task['clip_id']} "
                        f"| label={task['label']} | status={res_status}"
                    )
        finally:
            face_mesh.close()

    log.info(
        f"[{split}] DONE: ok={n_ok} skipped={n_skipped} no_face={n_no_face} "
        f"failed={n_failed} total_sequences={sum(1 for e in manifest if e.get('status') in ('ok','skipped_existing'))}"
    )
    log.info(f"[{split}] Missing videos: {len(missing_vids)}")
    return manifest


# ===========================================================================
# Smoke test reporting
# ===========================================================================

def smoke_test_report(manifest: List[dict]) -> None:
    """
    Print concrete sample feature vectors for verification.
    """
    log.info("\n" + "="*70)
    log.info("SMOKE TEST — Sample Sequence Inspection")
    log.info("="*70)

    ok_entries = [e for e in manifest if e.get("status") == "ok"]
    if not ok_entries:
        log.warning("No OK sequences to inspect.")
        return

    # Inspect first 3 sequences
    for entry in ok_entries[:3]:
        npz_path = entry["npz"]
        log.info(f"\nFile: {Path(npz_path).name}")
        log.info(f"  clip_id    : {entry['clip_id']}")
        log.info(f"  split      : {entry['split']}")
        log.info(f"  label      : {entry['label']}")
        log.info(f"  window_idx : {entry['window_idx']}")

        try:
            data = np.load(npz_path, allow_pickle=False)
            f = data["features"]
            m = data["mask"]
            lbl = int(data["label"])

            log.info(f"  features.shape  : {f.shape}")
            log.info(f"  features.dtype  : {f.dtype}")
            log.info(f"  mask.shape      : {m.shape}")
            log.info(f"  mask.dtype      : {m.dtype}")
            log.info(f"  label           : {lbl}")
            log.info(f"  NaN count       : {np.sum(np.isnan(f))}")
            log.info(f"  Inf count       : {np.sum(np.isinf(f))}")
            log.info(f"  valid frames    : {int(m.sum())} / {len(m)}")
            log.info(f"  mask            : {m.tolist()}")

            # Print first 3 valid-face feature vectors
            valid_idxs = np.where(m > 0)[0]
            if len(valid_idxs) == 0:
                log.info("  NO VALID FACE FRAMES in this window")
            else:
                log.info("  Sample feature vectors (valid-face frames):")
                for t in valid_idxs[:3]:
                    fvec = f[t]
                    named = {FEATURE_NAMES[i]: round(float(fvec[i]), 5) for i in range(FEATURE_DIM)}
                    log.info(f"    frame t={t}: {named}")

        except Exception as e:
            log.error(f"  FAILED to read NPZ: {e}")


# ===========================================================================
# Validate-only mode: inspect existing NPZ files
# ===========================================================================

def validate_existing_npz(split: str) -> dict:
    """
    Scan all NPZ files in the output directory for a split.
    Report valid, invalid-canonical, and corrupt files.
    """
    out_dir = OUT_BASE / split
    if not out_dir.exists():
        log.info(f"[validate] {split}: output dir does not exist yet.")
        return {"split": split, "n_valid": 0, "n_invalid": 0, "n_corrupt": 0}

    npz_files = list(out_dir.glob("*.npz"))
    n_valid = n_invalid = n_corrupt = 0
    for p in npz_files:
        try:
            data = np.load(str(p), allow_pickle=False)
            f = data["features"]
            m = data["mask"]
            lbl = int(data["label"])
            if f.shape == (SEQUENCE_LENGTH, FEATURE_DIM) and m.shape == (SEQUENCE_LENGTH,) and lbl in (0,1,2,3):
                n_valid += 1
            else:
                n_invalid += 1
                log.warning(f"[validate/{split}] INVALID: {p.name} shape={f.shape}")
        except Exception as e:
            n_corrupt += 1
            log.warning(f"[validate/{split}] CORRUPT: {p.name} — {e}")

    log.info(f"[validate/{split}] total={len(npz_files)} valid={n_valid} invalid={n_invalid} corrupt={n_corrupt}")
    return {"split": split, "n_total": len(npz_files), "n_valid": n_valid, "n_invalid": n_invalid, "n_corrupt": n_corrupt}


# ===========================================================================
# Main entry point
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Canonical DAiSEE sequence extractor v2.0 — video-only pipeline"
    )
    parser.add_argument(
        "--splits", nargs="+",
        default=["train"],
        choices=["train", "validation", "test"],
        help="DAiSEE splits to process (default: train only)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from previous run — same as --skip-existing",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip clips whose canonical NPZ sequences already exist and are valid",
    )
    parser.add_argument(
        "--max-videos", type=int, default=None,
        help="Limit the number of videos processed per split (useful for smoke test)",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Process 5-10 videos per split, then print detailed inspection report",
    )
    parser.add_argument(
        "--validate-only", action="store_true",
        help="Do not extract; only validate existing NPZ files in the output directory",
    )
    parser.add_argument(
        "--no-leakage-check", action="store_true",
        help="Skip participant leakage check (faster, but less safe)",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel worker processes for extraction (default: 1)",
    )
    args = parser.parse_args()

    log.info("DAiSEE Canonical Sequence Extractor v2.0")
    log.info(f"Schema version      : {SCHEMA_VERSION}")
    log.info(f"Feature dim (F)     : {FEATURE_DIM}")
    log.info(f"Sequence length (T) : {SEQUENCE_LENGTH}")
    log.info(f"Target FPS          : {TARGET_FPS}")
    log.info(f"Stride (frames)     : {STRIDE_FRAMES}")
    log.info(f"Output directory    : {OUT_BASE}")
    log.info(f"Splits              : {args.splits}")

    if args.validate_only:
        log.info("\n--- VALIDATE-ONLY MODE ---")
        for split in args.splits:
            validate_existing_npz(split)
        return

    skip = args.skip_existing or args.resume
    max_vids = args.max_videos
    if args.smoke_test and max_vids is None:
        max_vids = 8  # default smoke test limit

    all_manifest: List[dict] = []
    t0 = time.time()

    for split in args.splits:
        manifest = process_split(
            split,
            skip_existing=skip,
            max_videos=max_vids,
            smoke_test=args.smoke_test,
            num_workers=args.workers,
        )
        all_manifest.extend(manifest)

    # --- Availability summary ---
    log.info("\n" + "="*70)
    log.info("DATA AVAILABILITY SUMMARY")
    log.info("="*70)
    for split in ["train", "validation", "test"]:
        df = load_label_csv(split)
        vid_index = build_video_index(split)
        if df is None:
            log.info(f"  {split.upper()}: Label CSV not found")
            continue
        total_labeled = len(df)
        available     = sum(1 for _, r in df.iterrows() if r["clip_id"] in vid_index)
        missing       = total_labeled - available
        processed     = len([e for e in all_manifest if e.get("split") == split and e.get("status") in ("ok", "skipped_existing")])
        failed        = len([e for e in all_manifest if e.get("split") == split and e.get("status","").startswith("error")])
        log.info(f"  {split.upper()}")
        log.info(f"    Total labeled     : {total_labeled}")
        log.info(f"    Available (video) : {available}")
        log.info(f"    Missing (no file) : {missing}")
        log.info(f"    Processed (clips) : {processed}")
        log.info(f"    Failed            : {failed}")

    # --- Leakage check ---
    if not args.no_leakage_check:
        try:
            check_participant_leakage(all_manifest)
        except ValueError as e:
            log.error(str(e))
            sys.exit(1)

    # --- Save manifest ---
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SPLITS_DIR / "daisee_sequences_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f_out:
        json.dump(all_manifest, f_out, indent=2)
    log.info(f"\nManifest saved: {manifest_path} ({len(all_manifest)} entries)")

    # --- Label distribution report ---
    for split in args.splits:
        ok_entries = [e for e in all_manifest if e.get("split") == split and e.get("status") in ("ok",)]
        if ok_entries:
            dist = dict(sorted(Counter(e["label"] for e in ok_entries).items()))
            log.info(f"  [{split}] New sequences: {len(ok_entries)} | label dist: {dist}")

    # --- Smoke test report ---
    if args.smoke_test:
        smoke_test_report(all_manifest)

    elapsed = time.time() - t0
    log.info(f"\nTotal elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log.info("Done. STOP — awaiting user approval before training.")


if __name__ == "__main__":
    main()
