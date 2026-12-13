# ==============================================================================
# LEGACY / DEPRECATED
# ==============================================================================
# This file is part of the OLD 136-dimensional clip-level preprocessing pipeline.
# It is preserved for reference ONLY.
#
# DO NOT use this file for new development.
# DO NOT import from this file in the active video-only pipeline.
#
# Status      : DEPRECATED
# Replacement : engagement-ai/preprocessing/extract_daisee_sequences.py
# Reason      : This extractor produces a single 136-dim clip-level feature
#               (temporal aggregation, no per-frame sequence, no attention mask).
#               The canonical pipeline requires [32, F] per-frame sequences
#               with uint8 attention masks and official DAiSEE 4-class labels.
#
# Safe to delete ONLY AFTER the new pipeline has been validated end-to-end.
# ==============================================================================
"""
preprocess_daisee.py
====================
DAiSEE offline preprocessing pipeline (multiprocessing-accelerated).

For each clip in Train/Validation/Test:
  1. Read official split from DAiSEE label CSVs (no path assumptions).
  2. Locate the video file on disk.
  3. Extract MediaPipe FaceMesh features per-frame (head pose + AU-proxy landmarks).
  4. Derive a fixed-length feature vector per clip via temporal aggregation.
  5. Save (features, label) to data/processed/daisee/{split}/<ClipID>.npz
  6. Write a split manifest JSON for downstream training.

Feature vector (per clip): 136-dim
  - 6 head-pose stats  (mean/std yaw, pitch, roll)
  - 130 landmark distance features (mean/std of 65 inter-landmark distances)

Label: Engagement score (0-3, integer)

Usage:
  python preprocessing/preprocess_daisee.py [--splits train validation test] [--num-workers 8] [--max-per-split N] [--debug]
"""

import argparse
import json
import logging
import math
import multiprocessing as mp_proc
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

# -------------------------------------------------
# Paths
# -------------------------------------------------
DAISEE_ROOT   = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE")
DATASET_ROOT  = DAISEE_ROOT / "DataSet"
LABELS_ROOT   = DAISEE_ROOT / "Labels"

OUT_BASE      = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\daisee")
SPLITS_DIR    = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\splits")

LABEL_FILES = {
    "train":      LABELS_ROOT / "TrainLabels.csv",
    "validation": LABELS_ROOT / "ValidationLabels.csv",
    "test":       LABELS_ROOT / "TestLabels.csv",
}

SPLIT_DIRS = {
    "train":      DATASET_ROOT / "Train",
    "validation": DATASET_ROOT / "Validation",
    "test":       DATASET_ROOT / "Test",
}

# -------------------------------------------------
# MediaPipe setup
# -------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh

# 65 unique pairs of landmark indices for computing inter-landmark distances
# Feature dim: 65 * 2 (mean+std) + 6 (head pose) = 136
LANDMARK_PAIRS = [
    (159, 145), (158, 153), (157, 154), (160, 144),
    (386, 374), (387, 373), (385, 380), (388, 390),
    (33, 133),  (263, 362),
    (70, 159),  (107, 386), (55, 33),   (285, 263),
    (13, 14),   (78, 308),  (82, 312),  (81, 311),
    (80, 310),  (87, 317),
    (4, 152),   (33, 263),  (130, 359),
    (6, 122),   (6, 351),
    (205, 425), (70, 300),  (46, 47),
    (61, 291),  (57, 287),
    (17, 152),  (18, 152),
    (172, 397), (136, 365),
    (94, 13),   (10, 151),
    (33, 152),  (263, 152), (4, 6),
    (61, 39),   (291, 269), (13, 0),
    (14, 17),   (78, 82),   (308, 312),
    (61, 17),   (291, 17),  (107, 336),
    (55, 285),  (27, 257),  (21, 251),
    (162, 389), (127, 356), (116, 345),
    (234, 454), (93, 323),  (132, 361),
    (58, 288),  (171, 396), (150, 379),
    (149, 378), (148, 377), (176, 400),
    (0, 17),    (50, 280),
]

# -------------------------------------------------
# Logging
# -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# -------------------------------------------------
# Feature extraction helpers
# -------------------------------------------------

def _landmark_to_np(lm_list, img_w: int, img_h: int) -> np.ndarray:
    arr = np.zeros((478, 3), dtype=np.float32)
    for i, lm in enumerate(lm_list.landmark):
        arr[i, 0] = lm.x * img_w
        arr[i, 1] = lm.y * img_h
        arr[i, 2] = lm.z * img_w
    return arr


def _head_pose_from_landmarks(lm: np.ndarray) -> Tuple[float, float, float]:
    nose_tip    = lm[1, :2]
    l_eye       = lm[33, :2]
    r_eye       = lm[263, :2]
    chin        = lm[152, :2]

    eye_center   = (l_eye + r_eye) / 2.0
    eye_vec      = r_eye - l_eye
    roll         = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))

    eye_chin_mid_y = (eye_center[1] + chin[1]) / 2.0
    pitch_offset   = nose_tip[1] - eye_chin_mid_y
    face_height    = chin[1] - eye_center[1] + 1e-6
    pitch          = math.degrees(math.atan2(pitch_offset, face_height))

    yaw_offset  = nose_tip[0] - eye_center[0]
    face_width  = (r_eye[0] - l_eye[0]) + 1e-6
    yaw         = math.degrees(math.atan2(yaw_offset, face_width))

    return float(yaw), float(pitch), float(roll)


def _inter_landmark_distances(lm: np.ndarray) -> np.ndarray:
    dists = []
    for (i, j) in LANDMARK_PAIRS:
        d = np.linalg.norm(lm[i, :2] - lm[j, :2])
        dists.append(d)
    return np.array(dists, dtype=np.float32)


def extract_features_from_video(
    video_path: Path,
    max_frames: int = 300,
    sample_rate: int = 1,
    face_mesh = None,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frame_yaw, frame_pitch, frame_roll, frame_dists = [], [], [], []
    frame_idx = 0
    processed = 0

    def _process_stream(mesh):
        nonlocal frame_idx, processed
        while processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % sample_rate != 0:
                continue

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = mesh.process(rgb)

            if results.multi_face_landmarks:
                lm = _landmark_to_np(results.multi_face_landmarks[0], w, h)
                yaw, pitch, roll = _head_pose_from_landmarks(lm)
                dists = _inter_landmark_distances(lm)

                frame_yaw.append(yaw)
                frame_pitch.append(pitch)
                frame_roll.append(roll)
                frame_dists.append(dists)
                processed += 1

    if face_mesh is not None:
        _process_stream(face_mesh)
    else:
        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        ) as local_mesh:
            _process_stream(local_mesh)

    cap.release()

    if not frame_yaw:
        return None

    yaw_a   = np.array(frame_yaw)
    pitch_a = np.array(frame_pitch)
    roll_a  = np.array(frame_roll)
    dists_a = np.stack(frame_dists)  # (T, 65)

    pose_feats = np.array([
        yaw_a.mean(), yaw_a.std(),
        pitch_a.mean(), pitch_a.std(),
        roll_a.mean(), roll_a.std(),
    ], dtype=np.float32)

    dist_feats = np.concatenate([dists_a.mean(axis=0), dists_a.std(axis=0)])  # 130

    return np.concatenate([pose_feats, dist_feats]).astype(np.float32)  # 136


# -------------------------------------------------
# Multiprocessing worker setup
# -------------------------------------------------
_worker_mesh = None

def init_worker():
    global _worker_mesh
    _worker_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )


def _process_clip_task(task_tuple) -> dict:
    global _worker_mesh
    clip_stem, split, engagement, video_path_str, out_npz_str = task_tuple

    out_npz = Path(out_npz_str)
    if out_npz.exists():
        return {"clip_id": clip_stem, "split": split, "label": engagement,
                "npz": out_npz_str, "status": "cached", "feature_dim": 136}

    if video_path_str is None:
        return {"clip_id": clip_stem, "split": split, "label": engagement,
                "npz": out_npz_str, "status": "no_video", "feature_dim": None}

    try:
        feats = extract_features_from_video(Path(video_path_str), face_mesh=_worker_mesh)
        if feats is None:
            return {"clip_id": clip_stem, "split": split, "label": engagement,
                    "npz": out_npz_str, "status": "no_face", "feature_dim": None}

        np.savez_compressed(out_npz_str, features=feats, label=np.array(engagement, dtype=np.int64))
        return {"clip_id": clip_stem, "split": split, "label": engagement,
                "npz": out_npz_str, "status": "ok", "feature_dim": int(feats.shape[0])}
    except Exception as e:
        return {"clip_id": clip_stem, "split": split, "label": engagement,
                "npz": out_npz_str, "status": f"error: {e}", "feature_dim": None}


# -------------------------------------------------
# Video locator
# -------------------------------------------------

def build_video_index(split: str) -> Dict[str, Path]:
    split_dir = SPLIT_DIRS[split]
    index = {}
    for vid_file in split_dir.rglob("*"):
        if vid_file.suffix.lower() in {".avi", ".mp4"}:
            index[vid_file.stem] = vid_file
    return index


# -------------------------------------------------
# Main pipeline
# -------------------------------------------------

def preprocess_split(split: str, max_clips=None, debug=False, num_workers=8):
    log.info(f"{'='*60}")
    log.info(f"Processing split: {split.upper()} (workers={num_workers})")
    log.info(f"{'='*60}")

    label_file = LABEL_FILES[split]
    df = pd.read_csv(label_file)
    df.columns = [c.strip() for c in df.columns]
    log.info(f"Labels loaded: {len(df)} rows from {label_file}")

    log.info(f"Building video index for split: {split} ...")
    vid_index = build_video_index(split)
    log.info(f"Found {len(vid_index)} video files in split dir")

    out_dir = OUT_BASE / split
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    skipped_no_video = 0
    skipped_no_face  = 0
    processed_ok     = 0
    errors           = 0

    tasks = []
    total_target = min(len(df), max_clips) if max_clips else len(df)

    for row_idx, row in df.iterrows():
        if max_clips and (len(manifest) + len(tasks)) >= max_clips:
            break

        clip_id    = str(row["ClipID"]).strip()
        clip_stem  = Path(clip_id).stem
        engagement = int(row["Engagement"])
        out_npz    = out_dir / f"{clip_stem}.npz"

        # Fast cache check
        if out_npz.exists():
            manifest.append({"clip_id": clip_stem, "split": split, "label": engagement,
                             "npz": str(out_npz), "status": "cached", "feature_dim": 136})
            processed_ok += 1
            continue

        video_path = vid_index.get(clip_stem)
        video_path_str = str(video_path) if video_path else None
        tasks.append((clip_stem, split, engagement, video_path_str, str(out_npz)))

    log.info(f"[{split}] {processed_ok} cached clips ready, {len(tasks)} clips queued for processing")

    with tqdm(total=total_target, initial=processed_ok, desc=f"[{split}]", unit="clip") as pbar:
        if tasks:
            if num_workers > 1:
                with mp_proc.Pool(processes=num_workers, initializer=init_worker) as pool:
                    for res in pool.imap_unordered(_process_clip_task, tasks, chunksize=4):
                        manifest.append(res)
                        status = res["status"]
                        if status in ("ok", "cached"):
                            processed_ok += 1
                        elif status == "no_video":
                            skipped_no_video += 1
                        elif status == "no_face":
                            skipped_no_face += 1
                        else:
                            errors += 1
                        pbar.update(1)
            else:
                init_worker()
                for t in tasks:
                    res = _process_clip_task(t)
                    manifest.append(res)
                    status = res["status"]
                    if status in ("ok", "cached"):
                        processed_ok += 1
                    elif status == "no_video":
                        skipped_no_video += 1
                    elif status == "no_face":
                        skipped_no_face += 1
                    else:
                        errors += 1
                    pbar.update(1)

    log.info(f"[{split}] DONE => ok/cached={processed_ok}, no_video={skipped_no_video}, "
             f"no_face={skipped_no_face}, errors={errors}")
    return manifest


def save_manifest(all_manifest):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SPLITS_DIR / "daisee_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(all_manifest, f, indent=2)
    log.info(f"Manifest saved: {manifest_path} ({len(all_manifest)} entries)")

    from collections import Counter
    for split in ["train", "validation", "test"]:
        entries = [e for e in all_manifest if e["split"] == split and e.get("status") in ("ok", "cached")]
        label_dist = dict(sorted(Counter(e["label"] for e in entries).items()))
        log.info(f"  [{split}] {len(entries)} clips | labels: {label_dist}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess DAiSEE dataset (multiprocessed)")
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                        choices=["train", "validation", "test"])
    parser.add_argument("--num-workers", type=int, default=8,
                        help="Number of parallel worker processes (default: 8)")
    args = parser.parse_args()

    log.info("DAiSEE Preprocessing Pipeline (Multiprocessed)")
    log.info(f"Dataset root : {DAISEE_ROOT}")
    log.info(f"Output base  : {OUT_BASE}")
    log.info(f"Splits       : {args.splits}")
    log.info(f"Workers      : {args.num_workers}")
    if args.max_per_split:
        log.info(f"Max per split: {args.max_per_split}")

    all_manifest = []
    t0 = time.time()

    for split in args.splits:
        manifest = preprocess_split(split, max_clips=args.max_per_split, debug=args.debug, num_workers=args.num_workers)
        all_manifest.extend(manifest)

    save_manifest(all_manifest)
    elapsed = time.time() - t0
    log.info(f"\nTotal elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log.info("DAiSEE preprocessing complete.")


if __name__ == "__main__":
    main()

