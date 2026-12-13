"""Sequential (real-time style) demonstration on a video file.

This is a DEMONSTRATION of online windowing. It is not a substitute for
offline held-out participant evaluation.
"""

from __future__ import annotations

from typing import Iterator, List, Optional

import cv2
import numpy as np

from .config import SAMPLE_FPS, STRIDE_SEC, WINDOW_SEC
from .cv_pipeline import FaceMeshExtractor, FrameVisual
from .normalize import TrainOnlyNormalizer
from .window_features import aggregate_window


def format_hms(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def simulate_realtime(
    video_path: str,
    participant_id: str,
    model,
    normalizer: TrainOnlyNormalizer,
    columns: List[str],
    window_sec: float = WINDOW_SEC,
    stride_sec: float = STRIDE_SEC,
    sample_fps: float = SAMPLE_FPS,
) -> Iterator[dict]:
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    extractor = FaceMeshExtractor()
    buf: List[FrameVisual] = []
    next_emit = window_sec
    frame_i = 0
    step = max(int(round(fps / sample_fps)), 1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_i % step != 0:
                frame_i += 1
                continue
            ts = frame_i / max(fps, 1e-6)
            buf.append(extractor.process(frame, ts))
            buf = [f for f in buf if f.timestamp_s > ts - window_sec - 1e-6]
            if ts + 1e-6 >= next_emit:
                feats = aggregate_window(buf, window_sec)
                row = {c: feats.get(c, np.nan) for c in columns}
                import pandas as pd

                X = normalizer.transform(pd.DataFrame([row]))
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0]
                    pred = int(np.argmax(proba))
                    conf = float(np.max(proba))
                else:
                    pred = int(model.predict(X)[0])
                    conf = None
                    proba = None
                yield {
                    "mode": "REALTIME_DEMONSTRATION",
                    "scientifically_validated": False,
                    "participant_id": participant_id,
                    "time": format_hms(ts),
                    "timestamp_s": ts,
                    "engagement_class": pred,
                    "engagement_score_0_3": pred,
                    "confidence": conf,
                    "proba": None if proba is None else [float(x) for x in proba],
                    "face_presence": feats.get("face_presence"),
                    "head_yaw": feats.get("head_yaw"),
                }
                next_emit += stride_sec
            frame_i += 1
    finally:
        extractor.close()
        cap.release()
