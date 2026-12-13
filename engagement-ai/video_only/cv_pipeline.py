"""Frame-level computer vision: face, landmarks, head pose, approximate gaze.

Gaze from iris landmarks is an APPROXIMATION (uncalibrated, camera-relative).
It is not a precise eye-tracker.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import cv2
import numpy as np

# Generic 3D face model (mm) for solvePnP — same convention as common OpenCV examples.
_FACE_3D = np.array(
    [
        [0.0, 0.0, 0.0],  # nose tip
        [0.0, -330.0, -65.0],  # chin
        [-225.0, 170.0, -135.0],  # left eye outer
        [225.0, 170.0, -135.0],  # right eye outer
        [-150.0, -150.0, -125.0],  # left mouth
        [150.0, -150.0, -125.0],  # right mouth
    ],
    dtype=np.float64,
)

# MediaPipe FaceMesh indices
IDX_NOSE = 1
IDX_CHIN = 152
IDX_LEFT_EYE_OUTER = 33
IDX_RIGHT_EYE_OUTER = 263
IDX_LEFT_MOUTH = 61
IDX_RIGHT_MOUTH = 291
IDX_LEFT_EYE_INNER = 133
IDX_RIGHT_EYE_INNER = 362
IDX_LEFT_UPPER = 159
IDX_LEFT_LOWER = 145
IDX_RIGHT_UPPER = 386
IDX_RIGHT_LOWER = 374
LEFT_IRIS = list(range(468, 473))
RIGHT_IRIS = list(range(473, 478))
MOUTH_UPPER = 13
MOUTH_LOWER = 14

# Sparse landmarks used for motion (stable subset)
MOTION_LANDMARKS = [1, 33, 61, 133, 152, 263, 291, 362, 13, 14, 159, 145, 386, 374]


@dataclass
class FrameVisual:
    timestamp_s: float
    face_present: float
    face_confidence: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    face_size: float
    bbox_cx: float
    bbox_cy: float
    head_yaw: float
    head_pitch: float
    head_roll: float
    approx_gaze_x: float
    approx_gaze_y: float
    eye_openness: float
    mouth_openness: float
    landmark_vec: Optional[np.ndarray] = None

    def pose_ok(self) -> bool:
        return self.face_present > 0.5 and np.isfinite(self.head_yaw)


class FaceMeshExtractor:
    """MediaPipe FaceMesh wrapper. One primary face per frame (DAiSEE is single-person)."""

    def __init__(self, min_detection_confidence: float = 0.4):
        import mediapipe as mp

        self._mp = mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.4,
        )

    def close(self):
        self._mesh.close()

    def process(self, frame_bgr: np.ndarray, timestamp_s: float) -> FrameVisual:
        h, w = frame_bgr.shape[:2]
        empty = FrameVisual(
            timestamp_s=timestamp_s,
            face_present=0.0,
            face_confidence=0.0,
            bbox_x=np.nan,
            bbox_y=np.nan,
            bbox_w=np.nan,
            bbox_h=np.nan,
            face_size=np.nan,
            bbox_cx=np.nan,
            bbox_cy=np.nan,
            head_yaw=np.nan,
            head_pitch=np.nan,
            head_roll=np.nan,
            approx_gaze_x=np.nan,
            approx_gaze_y=np.nan,
            eye_openness=np.nan,
            mouth_openness=np.nan,
            landmark_vec=None,
        )
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return empty

        lm = result.multi_face_landmarks[0].landmark
        xs = np.array([p.x for p in lm], dtype=np.float64)
        ys = np.array([p.y for p in lm], dtype=np.float64)
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        bw, bh = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        # MediaPipe FaceMesh does not expose a calibrated detection score; use
        # landmark presence density in-frame as a proxy confidence (0-1).
        in_frame = float(np.mean((xs >= 0) & (xs <= 1) & (ys >= 0) & (ys <= 1)))

        yaw, pitch, roll = _head_pose_pnp(lm, w, h)
        gaze_x, gaze_y = _approx_gaze(lm)
        ear_l = _eye_aspect(lm[IDX_LEFT_EYE_OUTER], lm[IDX_LEFT_EYE_INNER], lm[IDX_LEFT_UPPER], lm[IDX_LEFT_LOWER])
        ear_r = _eye_aspect(lm[IDX_RIGHT_EYE_OUTER], lm[IDX_RIGHT_EYE_INNER], lm[IDX_RIGHT_UPPER], lm[IDX_RIGHT_LOWER])
        mouth = abs(lm[MOUTH_UPPER].y - lm[MOUTH_LOWER].y) / (bw + 1e-6)

        motion_vec = np.array(
            [[lm[i].x, lm[i].y, lm[i].z] for i in MOTION_LANDMARKS],
            dtype=np.float32,
        ).reshape(-1)

        return FrameVisual(
            timestamp_s=timestamp_s,
            face_present=1.0,
            face_confidence=in_frame,
            bbox_x=x0,
            bbox_y=y0,
            bbox_w=bw,
            bbox_h=bh,
            face_size=bw * bh,
            bbox_cx=x0 + 0.5 * bw,
            bbox_cy=y0 + 0.5 * bh,
            head_yaw=yaw,
            head_pitch=pitch,
            head_roll=roll,
            approx_gaze_x=gaze_x,
            approx_gaze_y=gaze_y,
            eye_openness=float(np.clip(0.5 * (ear_l + ear_r), 0.0, 1.0)),
            mouth_openness=float(np.clip(mouth * 8.0, 0.0, 1.0)),
            landmark_vec=motion_vec,
        )


def _lm_xy(lm, idx, w, h):
    p = lm[idx]
    return np.array([p.x * w, p.y * h], dtype=np.float64)


def _head_pose_pnp(lm, w: int, h: int):
    image_points = np.array(
        [
            _lm_xy(lm, IDX_NOSE, w, h),
            _lm_xy(lm, IDX_CHIN, w, h),
            _lm_xy(lm, IDX_LEFT_EYE_OUTER, w, h),
            _lm_xy(lm, IDX_RIGHT_EYE_OUTER, w, h),
            _lm_xy(lm, IDX_LEFT_MOUTH, w, h),
            _lm_xy(lm, IDX_RIGHT_MOUTH, w, h),
        ],
        dtype=np.float64,
    )
    focal = float(w)
    cam = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))
    ok, rvec, _tvec = cv2.solvePnP(_FACE_3D, image_points, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return np.nan, np.nan, np.nan
    rot, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    pitch = float(np.degrees(np.arctan2(-rot[2, 0], sy)))
    yaw = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    roll = float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))
    return yaw, pitch, roll


def _approx_gaze(lm):
    """Iris center relative to eye corners. Uncalibrated approximation in [-1, 1]."""
    if len(lm) < 478:
        return np.nan, np.nan

    def one_eye(outer_i, inner_i, iris_ids):
        outer = np.array([lm[outer_i].x, lm[outer_i].y])
        inner = np.array([lm[inner_i].x, lm[inner_i].y])
        iris = np.mean([[lm[i].x, lm[i].y] for i in iris_ids], axis=0)
        mid = 0.5 * (outer + inner)
        width = np.linalg.norm(inner - outer) + 1e-6
        height = abs(lm[outer_i].y - lm[inner_i].y) + width * 0.35
        gx = (iris[0] - mid[0]) / width
        gy = (iris[1] - mid[1]) / (height + 1e-6)
        return gx, gy

    lx, ly = one_eye(IDX_LEFT_EYE_OUTER, IDX_LEFT_EYE_INNER, LEFT_IRIS)
    rx, ry = one_eye(IDX_RIGHT_EYE_OUTER, IDX_RIGHT_EYE_INNER, RIGHT_IRIS)
    return float(np.clip(0.5 * (lx + rx), -1, 1)), float(np.clip(0.5 * (ly + ry), -1, 1))


def _eye_aspect(outer, inner, upper, lower) -> float:
    horiz = np.hypot(outer.x - inner.x, outer.y - inner.y) + 1e-6
    vert = abs(upper.y - lower.y)
    return float(vert / horiz)


def frame_visual_to_dict(fv: FrameVisual) -> dict:
    d = asdict(fv)
    d.pop("landmark_vec", None)
    return d
