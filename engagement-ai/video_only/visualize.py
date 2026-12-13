"""Visual debugging overlays for selected clips."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import DEBUG_DIR, SAMPLE_FPS
from .cv_pipeline import FaceMeshExtractor
from .extract import sample_frame_indices


def render_debug_video(
    video_path: str,
    out_path: Optional[Path] = None,
    max_seconds: float = 10.0,
    prediction_text: str = "",
    feature_text: str = "",
) -> Path:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    video_path = str(video_path)
    stem = Path(video_path).stem
    out_path = Path(out_path) if out_path else DEBUG_DIR / f"{stem}_debug.mp4"

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), max(SAMPLE_FPS, 5.0), (w, h))
    extractor = FaceMeshExtractor()
    indices = sample_frame_indices(n_frames, fps, SAMPLE_FPS)
    max_idx = int(max_seconds * fps)
    indices = [i for i in indices if i <= max_idx]

    try:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            ts = idx / max(fps, 1e-6)
            vis = extractor.process(frame, ts)
            overlay = frame.copy()
            if vis.face_present > 0.5 and np.isfinite(vis.bbox_x):
                x0 = int(vis.bbox_x * w)
                y0 = int(vis.bbox_y * h)
                x1 = int((vis.bbox_x + vis.bbox_w) * w)
                y1 = int((vis.bbox_y + vis.bbox_h) * h)
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 220, 0), 2)
                # Pose axes via nose
                nose = (int((vis.bbox_cx) * w), int((vis.bbox_cy) * h))
                cv2.circle(overlay, nose, 4, (0, 0, 255), -1)
                yaw_txt = f"yaw={vis.head_yaw:.1f} pitch={vis.head_pitch:.1f} roll={vis.head_roll:.1f}"
            else:
                yaw_txt = "NO FACE"

            lines = [
                f"t={ts:06.2f}s  {yaw_txt}",
                f"EAR={vis.eye_openness:.3f}  approx_gaze=({vis.approx_gaze_x:.2f},{vis.approx_gaze_y:.2f}) [UNCALIBRATED]",
                feature_text[:90],
                prediction_text[:90],
            ]
            y = 22
            for line in lines:
                if not line:
                    continue
                cv2.putText(overlay, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(overlay, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                y += 20
            writer.write(overlay)
    finally:
        extractor.close()
        cap.release()
        writer.release()
    return out_path


def save_debug_stills(video_path: str, n_stills: int = 6) -> list:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    extractor = FaceMeshExtractor()
    idxs = sample_frame_indices(n_frames, fps, SAMPLE_FPS)
    if not idxs:
        cap.release()
        extractor.close()
        return []
    pick = np.linspace(0, len(idxs) - 1, num=min(n_stills, len(idxs)), dtype=int)
    paths = []
    try:
        for k, pi in enumerate(pick):
            idx = idxs[int(pi)]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            vis = extractor.process(frame, idx / max(fps, 1.0))
            h, w = frame.shape[:2]
            if vis.face_present > 0.5 and np.isfinite(vis.bbox_x):
                x0, y0 = int(vis.bbox_x * w), int(vis.bbox_y * h)
                x1, y1 = int((vis.bbox_x + vis.bbox_w) * w), int((vis.bbox_y + vis.bbox_h) * h)
                cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 220, 0), 2)
            cv2.putText(
                frame,
                f"t={idx/fps:.2f}s present={vis.face_present:.0f} yaw={vis.head_yaw:.1f}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            out = DEBUG_DIR / f"{Path(video_path).stem}_still_{k}.jpg"
            cv2.imwrite(str(out), frame)
            paths.append(str(out))
    finally:
        extractor.close()
        cap.release()
    return paths
