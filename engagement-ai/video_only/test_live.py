"""Interactive tester for the YoomX video engagement pipeline.

Supports:
1. Live Webcam:
   python -m video_only.test_live --webcam
2. Pre-recorded Video File:
   python -m video_only.test_live --video path/to/video.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Ensure package is on sys.path
_PKG_PARENT = Path(__file__).resolve().parent.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from video_only.config import (
    CLASS_NAMES,
    EAR_BLINK_THRESHOLD,
    FEATURE_GROUPS,
    SAMPLE_FPS,
    STRIDE_SEC,
    WINDOW_FEATURE_COLUMNS,
    WINDOW_SEC,
)
from video_only.cv_pipeline import FaceMeshExtractor, FrameVisual
from video_only.train_eval import train_static
from video_only.window_features import aggregate_window


def load_or_train_evaluator():
    """Load cached features or train a fast baseline model on extracted DAiSEE features."""
    features_csv = Path(__file__).resolve().parent / "outputs" / "video_features.csv"
    if features_csv.exists():
        df = pd.read_csv(features_csv)
        if len(df) >= 20:
            cols = [c for c in WINDOW_FEATURE_COLUMNS if c in df.columns]
            res = train_static(df, cols)
            model = res["models"].get("logreg")
            normalizer = res["normalizer"]
            return model, normalizer, cols
    return None, None, []


def draw_hud(frame, vis: FrameVisual, engagement_info: dict, fps_display: float):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Dark background card for HUD metrics (top-left)
    cv2.rectangle(overlay, (10, 10), (360, 230), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Title
    cv2.putText(frame, "YoomX Video Engagement AI", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2)
    cv2.putText(frame, f"FPS: {fps_display:.1f}", (280, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    if vis.face_present > 0.5 and np.isfinite(vis.bbox_x):
        # Bounding box
        x0 = int(vis.bbox_x * w)
        y0 = int(vis.bbox_y * h)
        x1 = int((vis.bbox_x + vis.bbox_w) * w)
        y1 = int((vis.bbox_y + vis.bbox_h) * h)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 220, 100), 2)

        # Nose pointer
        cx = int(vis.bbox_cx * w)
        cy = int(vis.bbox_cy * h)
        cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)

        # Metrics text
        cv2.putText(
            frame,
            f"Head Pose: Y:{vis.head_yaw:+.1f} P:{vis.head_pitch:+.1f} R:{vis.head_roll:+.1f}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

        eye_color = (0, 255, 0) if vis.eye_openness > EAR_BLINK_THRESHOLD else (0, 0, 255)
        cv2.putText(
            frame,
            f"Eye Openness: {vis.eye_openness:.3f} {'(Blink)' if vis.eye_openness <= EAR_BLINK_THRESHOLD else ''}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            eye_color,
            1,
        )

        cv2.putText(
            frame,
            f"Gaze Offset: X:{vis.approx_gaze_x:+.2f} Y:{vis.approx_gaze_y:+.2f}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            f"Mouth Openness: {vis.mouth_openness:.3f}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
        )
    else:
        cv2.putText(frame, "NO FACE DETECTED", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Engagement status badge
    cls_idx = engagement_info.get("class", None)
    conf = engagement_info.get("confidence", 0.0)

    label_map = {
        0: ("VERY LOW", (0, 0, 255)),
        1: ("LOW", (0, 140, 255)),
        2: ("HIGH", (0, 220, 0)),
        3: ("VERY HIGH", (0, 255, 120)),
    }

    if cls_idx is not None and cls_idx in label_map:
        name, color = label_map[cls_idx]
        cv2.putText(frame, "ENGAGEMENT:", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"{name} ({cls_idx})", (135, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.putText(frame, f"Confidence: {conf * 100:.1f}%", (20, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

        # Confidence bar
        bar_x, bar_y, bar_w, bar_h = 140, 195, 180, 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
        fill_w = int(bar_w * np.clip(conf, 0.0, 1.0))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
    else:
        status = engagement_info.get("status", "Buffering window...")
        cv2.putText(frame, status, (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    return frame


def run_test(source, is_webcam: bool = False, output_path: str = None, max_duration_sec: float = None):
    print(f"\n[YoomX] Starting video test on: {'Live Webcam (0)' if is_webcam else source}")
    cap = cv2.VideoCapture(0 if is_webcam else source)
    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        return

    model, normalizer, model_cols = load_or_train_evaluator()
    if model:
        print(f"[YoomX] Loaded trained video engagement model ({len(model_cols)} features).")
    else:
        print("[YoomX] Note: Running in feature extraction & heuristic mode (no trained model loaded).")

    extractor = FaceMeshExtractor()
    recent_frames = deque()
    last_window_time = time.time()
    last_sample_time = 0.0
    sample_interval = 1.0 / SAMPLE_FPS

    engagement_info = {"status": f"Buffering ({WINDOW_SEC:.0f}s window)..."}
    frame_count = 0
    t_start = time.time()
    fps_display = 0.0

    writer = None
    if output_path:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
        print(f"[YoomX] Recording annotated output to {output_path}")

    print("\n[Controls] Press 'q' or ESC in the video window to stop.\n")

    try:
        while True:
            t_now = time.time()
            if max_duration_sec and (t_now - t_start >= max_duration_sec):
                print(f"[YoomX] Reached maximum test duration of {max_duration_sec}s.")
                break

            ok, frame = cap.read()
            if not ok:
                break

            frame_count += 1
            if frame_count % 15 == 0:
                dt = t_now - t_start
                if dt > 0:
                    fps_display = 15.0 / dt
                t_start = t_now

            # Sample frames at target SAMPLE_FPS
            vis = None
            if t_now - last_sample_time >= sample_interval:
                last_sample_time = t_now
                vis = extractor.process(frame, t_now)
                recent_frames.append((t_now, vis))

            # Prune frames older than WINDOW_SEC
            while recent_frames and (t_now - recent_frames[0][0] > WINDOW_SEC):
                recent_frames.popleft()

            # Periodic window evaluation
            if t_now - last_window_time >= STRIDE_SEC and len(recent_frames) >= 8:
                last_window_time = t_now
                w_visuals = [f[1] for f in recent_frames]
                dur = recent_frames[-1][0] - recent_frames[0][0]
                feats = aggregate_window(w_visuals, max(dur, 1.0))

                if model and normalizer and model_cols:
                    feat_row = pd.DataFrame([feats])
                    for col in model_cols:
                        if col not in feat_row.columns:
                            feat_row[col] = 0.0
                    X = normalizer.transform(feat_row[model_cols])
                    pred_cls = int(model.predict(X)[0])
                    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
                    conf = float(proba[pred_cls]) if proba is not None else 1.0
                    engagement_info = {
                        "class": pred_cls,
                        "confidence": conf,
                    }
                else:
                    looking_away = feats.get("looking_away_duration_s", 0) > 1.5
                    no_face = feats.get("face_presence", 0) < 0.5
                    blink_freq = feats.get("blink_frequency_per_min", 15)
                    if no_face or looking_away:
                        h_cls, conf = 0, 0.85
                    elif blink_freq > 30:
                        h_cls, conf = 1, 0.65
                    else:
                        h_cls, conf = 2, 0.70
                    engagement_info = {"class": h_cls, "confidence": conf}

            current_vis = vis if vis is not None else (recent_frames[-1][1] if recent_frames else FrameVisual(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
            annotated = draw_hud(frame, current_vis, engagement_info, fps_display)

            if writer:
                writer.write(annotated)

            try:
                cv2.imshow("YoomX Live Engagement Test (Press 'q' to exit)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            except Exception:
                # Running headless / without display GUI
                pass
    finally:
        cap.release()
        if writer:
            writer.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[YoomX] Test finished.")


def main():
    parser = argparse.ArgumentParser(description="Test YoomX Video Engagement Pipeline")
    parser.add_argument("--webcam", action="store_true", help="Test live using default webcam (index 0)")
    parser.add_argument("--video", type=str, default=None, help="Path to video file (.mp4, .avi)")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save annotated output video")
    parser.add_argument("--duration", type=float, default=None, help="Max test duration in seconds")
    args = parser.parse_args()

    if args.webcam:
        run_test(0, is_webcam=True, output_path=args.out, max_duration_sec=args.duration)
    elif args.video:
        run_test(args.video, is_webcam=False, output_path=args.out, max_duration_sec=args.duration)
    else:
        test_clip = r"C:/Users/ASUS/Downloads/DAiSEE/DAiSEE/DataSet/Train/110001/1100011001/1100011001.avi"
        print(f"No argument provided. Running test on sample clip: {test_clip}")
        run_test(test_clip, is_webcam=False, output_path=args.out, max_duration_sec=args.duration)


if __name__ == "__main__":
    main()
