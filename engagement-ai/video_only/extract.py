"""Extract real per-window visual features from video files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import CACHE_DIR, SAMPLE_FPS, STRIDE_SEC, WINDOW_SEC
from .cv_pipeline import FaceMeshExtractor, FrameVisual
from .daisee import DaiseeClip
from .window_features import aggregate_window, window_bounds


def sample_frame_indices(n_frames: int, fps: float, sample_fps: float) -> List[int]:
    if n_frames <= 0:
        return []
    if fps <= 0:
        fps = 30.0
    step = max(int(round(fps / sample_fps)), 1)
    return list(range(0, n_frames, step))


def extract_clip_windows(
    clip: DaiseeClip,
    extractor: FaceMeshExtractor,
    window_sec: float = WINDOW_SEC,
    stride_sec: float = STRIDE_SEC,
    sample_fps: float = SAMPLE_FPS,
    cache_dir: Optional[Path] = None,
) -> List[dict]:
    cache_dir = cache_dir or CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{clip.video_id}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("window_sec") == window_sec and cached.get("stride_sec") == stride_sec:
            return cached["rows"]

    cap = cv2.VideoCapture(clip.video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1e-3:
        fps = 30.0
    duration = n_frames / fps if n_frames > 0 else 0.0
    keep_every = max(int(round(fps / sample_fps)), 1)

    frames: List[FrameVisual] = []
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % keep_every == 0:
            if frame.shape[1] > 480:
                scale = 480.0 / frame.shape[1]
                frame = cv2.resize(frame, (480, max(int(frame.shape[0] * scale), 1)))
            ts = frame_i / fps
            frames.append(extractor.process(frame, ts))
        frame_i += 1
    cap.release()

    bounds = window_bounds(duration, window_sec, stride_sec)
    rows = []
    for w_id, (t0, t1) in enumerate(bounds):
        wframes = [f for f in frames if t0 <= f.timestamp_s < t1 - 1e-9] or [
            f for f in frames if t0 <= f.timestamp_s <= t1
        ]
        dur = max(t1 - t0, 1e-6)
        feats = aggregate_window(wframes, dur)
        rows.append(
            {
                "participant_id": clip.participant_id,
                "video_id": clip.video_id,
                "video_path": clip.video_path,
                "timestamp": round(t0, 3),
                "window_id": w_id,
                "window_start_s": t0,
                "window_end_s": t1,
                "window_duration_s": dur,
                "n_sampled_frames_in_window": len(wframes),
                "clip_n_frames": n_frames,
                "clip_fps": fps,
                "clip_duration_s": duration,
                "n_windows_in_clip": len(bounds),
                **feats,
                "engagement_label": clip.engagement_label,
                "label_is_proxy": False,
                "label_granularity": "clip_level",
                "approx_gaze_is_calibrated": False,
            }
        )

    payload = {
        "window_sec": window_sec,
        "stride_sec": stride_sec,
        "sample_fps": sample_fps,
        "rows": rows,
        "clip_n_frames": n_frames,
        "clip_fps": fps,
        "n_windows": len(rows),
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return rows


def extract_dataset(
    clips: List[DaiseeClip],
    max_clips: Optional[int] = None,
    max_clips_per_subject: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    selected: List[DaiseeClip] = list(clips)

    if max_clips_per_subject is not None:
        by_p: dict = {}
        for c in selected:
            by_p.setdefault(c.participant_id, []).append(c)
        picked = []
        for _pid, items in by_p.items():
            items = list(items)
            rng.shuffle(items)
            by_lab: dict = {}
            for c in items:
                by_lab.setdefault(int(c.engagement_label), []).append(c)
            round_robin = []
            while any(by_lab.values()):
                for lab in sorted(by_lab):
                    if by_lab[lab]:
                        round_robin.append(by_lab[lab].pop())
            picked.extend(round_robin[:max_clips_per_subject])
        selected = picked

    if max_clips is not None:
        rng.shuffle(selected)
        selected = selected[:max_clips]

    extractor = FaceMeshExtractor()
    all_rows: List[dict] = []
    try:
        for clip in tqdm(selected, desc="Extracting video windows"):
            try:
                all_rows.extend(extract_clip_windows(clip, extractor))
            except Exception as exc:
                print(f"[extract] skipped {clip.video_id}: {exc}")
    finally:
        extractor.close()

    df = pd.DataFrame(all_rows)
    return df
