"""Temporal window aggregation over real sampled frames."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np

from .config import (
    APPROX_GAZE_LOOKAWAY,
    EAR_BLINK_THRESHOLD,
    PITCH_LOOKAWAY_DEG,
    WINDOW_FEATURE_COLUMNS,
    YAW_LOOKAWAY_DEG,
)
from .cv_pipeline import FrameVisual


def _nanmean(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return np.nan
    return float(np.nanmean(x))


def _nanstd(x: np.ndarray) -> float:
    if x.size == 0 or np.all(np.isnan(x)):
        return np.nan
    if np.sum(np.isfinite(x)) < 2:
        return 0.0
    return float(np.nanstd(x))


def _series(frames: List[FrameVisual], attr: str) -> np.ndarray:
    return np.array([getattr(f, attr) for f in frames], dtype=np.float64)


def _motion_mag(frames: List[FrameVisual]) -> np.ndarray:
    out = []
    prev = None
    for f in frames:
        vec = f.landmark_vec
        if vec is None:
            out.append(np.nan)
            continue
        if prev is None:
            out.append(0.0)
        else:
            out.append(float(np.linalg.norm(vec.astype(np.float64) - prev.astype(np.float64))))
        prev = vec
    return np.array(out, dtype=np.float64)


def _blink_frequency(ear: np.ndarray, duration_s: float) -> float:
    if duration_s <= 0 or ear.size < 3 or np.all(np.isnan(ear)):
        return np.nan
    closed = ear < EAR_BLINK_THRESHOLD
    # Count open->closed transitions
    blinks = 0
    prev = False
    for c in closed:
        if np.isnan(c):
            continue
        c = bool(c)
        if c and not prev:
            blinks += 1
        prev = c
    return float(blinks * 60.0 / duration_s)


def aggregate_window(frames: List[FrameVisual], window_duration_s: float) -> dict:
    """Aggregate a real list of frames into one window feature vector."""
    n = len(frames)
    if n == 0:
        return {c: np.nan for c in WINDOW_FEATURE_COLUMNS}

    present = _series(frames, "face_present")
    face_presence = float(np.nanmean(present)) if present.size else 0.0
    missing = 1.0 - face_presence

    yaw = _series(frames, "head_yaw")
    pitch = _series(frames, "head_pitch")
    roll = _series(frames, "head_roll")
    gx = _series(frames, "approx_gaze_x")
    gy = _series(frames, "approx_gaze_y")
    ear = _series(frames, "eye_openness")
    mouth = _series(frames, "mouth_openness")
    size = _series(frames, "face_size")
    cx = _series(frames, "bbox_cx")
    cy = _series(frames, "bbox_cy")
    conf = _series(frames, "face_confidence")
    lm_motion = _motion_mag(frames)

    lookaway = (
        (np.abs(yaw) > YAW_LOOKAWAY_DEG)
        | (np.abs(pitch) > PITCH_LOOKAWAY_DEG)
        | (np.abs(gx) > APPROX_GAZE_LOOKAWAY)
    )
    lookaway = lookaway & np.isfinite(yaw)
    look_frac = float(np.mean(lookaway)) if lookaway.size else np.nan

    dx = np.diff(cx)
    dy = np.diff(cy)
    face_move = _nanmean(np.hypot(dx, dy)) if dx.size else 0.0
    dyaw = np.diff(yaw)
    dpitch = np.diff(pitch)
    droll = np.diff(roll)
    head_move = _nanmean(np.sqrt(dyaw**2 + dpitch**2 + droll**2)) if dyaw.size else 0.0
    dgx = np.diff(gx)
    dgy = np.diff(gy)
    gaze_change = _nanmean(np.hypot(dgx, dgy)) if dgx.size else 0.0

    # Position jitter: std of face centroid X + Y across window.
    # Distinct from landmark_motion (which measures intra-face shape change);
    # position_jitter measures global face translation in the frame.
    pos_jitter = _nanstd(cx) + _nanstd(cy)

    feats = {
        "face_presence": face_presence,
        "face_confidence": _nanmean(conf),
        "face_size": _nanmean(size),
        "bbox_cx": _nanmean(cx),
        "bbox_cy": _nanmean(cy),
        "missing_face_fraction": missing,
        "head_yaw": _nanmean(yaw),
        "head_pitch": _nanmean(pitch),
        "head_roll": _nanmean(roll),
        "head_yaw_std": _nanstd(yaw),
        "head_pitch_std": _nanstd(pitch),
        "head_roll_std": _nanstd(roll),
        "landmark_motion": _nanmean(lm_motion),
        "landmark_motion_std": _nanstd(lm_motion),
        "mouth_openness": _nanmean(mouth),
        "mouth_openness_std": _nanstd(mouth),
        "expression_activity": float(
            np.nanmean([_nanstd(mouth), _nanstd(ear)])
        ),
        "eye_openness": _nanmean(ear),
        "eye_openness_std": _nanstd(ear),
        "blink_frequency_per_min": _blink_frequency(ear, window_duration_s),
        "approx_gaze_x": _nanmean(gx),
        "approx_gaze_y": _nanmean(gy),
        "approx_gaze_x_std": _nanstd(gx),
        "approx_gaze_y_std": _nanstd(gy),
        "looking_away_duration_s": look_frac * window_duration_s if np.isfinite(look_frac) else np.nan,
        "looking_away_fraction": look_frac,
        "face_movement": float(face_move) if np.isfinite(face_move) else np.nan,
        "head_movement": float(head_move) if np.isfinite(head_move) else np.nan,
        "approx_gaze_change": float(gaze_change) if np.isfinite(gaze_change) else np.nan,
        # position_jitter: std(cx) + std(cy) — measures how much the face drifts
        # within the window (distinct from landmark_motion which measures shape change).
        "position_jitter": float(pos_jitter) if np.isfinite(pos_jitter) else np.nan,
    }
    return feats


def window_bounds(duration_s: float, window_sec: float, stride_sec: float) -> List[tuple]:
    if duration_s <= 0:
        return []
    bounds = []
    t = 0.0
    while t < duration_s - 1e-6:
        end = min(t + window_sec, duration_s)
        if end - t >= min(1.0, window_sec * 0.5):
            bounds.append((t, end))
        if t + stride_sec >= duration_s:
            break
        t += stride_sec
        if stride_sec <= 0:
            break
    if not bounds:
        bounds.append((0.0, duration_s))
    return bounds
