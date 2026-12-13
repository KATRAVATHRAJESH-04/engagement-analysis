# ==============================================================================
# LEGACY / DEPRECATED — AMI Multimodal Preprocessing
# ==============================================================================
# Preprocesses the AMI Meeting Corpus for auxiliary multi-task learning.
# This is OUT OF SCOPE for the current video-only engagement pipeline.
#
# Status      : DEPRECATED (AMI/multimodal scope removed)
# Safe to delete after the video-only pipeline is validated end-to-end.
# ==============================================================================
"""
preprocess_ami.py
=================
AMI Meeting Corpus offline preprocessing pipeline.

For each participant x 30-second window of session ES2002a:
  1. Extract audio MFCC features from headset WAV (13 MFCCs x mean/std = 26 dims)
  2. Extract video FaceMesh features from closeup AVI (same 136-dim as DAiSEE)
  3. Derive speaking ratio from words XML annotations
  4. Derive engagement proxy label (0-3) from speaking activity + head motion
  5. Save windowed features to data/processed/ami/<session>/<participant>_<window>.npz
  6. Write manifest JSON for downstream training.

Participant mapping:
  Participant A -> Headset-0.wav, Closeup1.avi
  Participant B -> Headset-1.wav, Closeup2.avi
  Participant C -> Headset-2.wav, Closeup3.avi
  Participant D -> Headset-3.wav, Closeup4.avi

Label derivation (engagement proxy, 0-3):
  Based on speaking_ratio and head_motion_magnitude:
  - High speaking + high motion -> 3 (very engaged)
  - High speaking OR high motion -> 2 (engaged)
  - Low speaking + low motion   -> 1 (disengaged)
  - Silent + no motion          -> 0 (very disengaged)

Usage:
  python preprocessing/preprocess_ami.py [--window-sec 30] [--debug]
"""

import argparse
import cv2
import json
import logging
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mediapipe as mp
import numpy as np
import scipy.io.wavfile as wav_io
from scipy.signal import butter, lfilter
from tqdm import tqdm

# -------------------------------------------------
# Paths
# -------------------------------------------------
AMI_ROOT    = Path(r"C:\AMI")
SESSION     = "ES2002a"
CORPUS_DIR  = AMI_ROOT / "amicorpus" / SESSION
VIDEO_DIR   = CORPUS_DIR / "video"
AUDIO_DIR   = CORPUS_DIR / "audio"
ANNOT_DIR   = AMI_ROOT / "annotations"
WORDS_DIR   = ANNOT_DIR / "words"

OUT_BASE    = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\ami")
SPLITS_DIR  = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\splits")

NITE_NS = "http://nite.sourceforge.net/"

# Participant mapping (letter -> headset index, closeup index)
PARTICIPANTS = {
    "A": {"headset": 0, "closeup": 1},
    "B": {"headset": 1, "closeup": 2},
    "C": {"headset": 2, "closeup": 3},
    "D": {"headset": 3, "closeup": 4},
}

# -------------------------------------------------
# MediaPipe setup (reuse same landmark pairs as DAiSEE)
# -------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh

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
]  # 65 pairs -> 130 dist dims -> total video 136 dims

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
# Audio helpers
# -------------------------------------------------

def load_wav(path: Path) -> Tuple[int, np.ndarray]:
    """Load WAV file, return (sample_rate, mono_float32_array)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rate, data = wav_io.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    return rate, data.astype(np.float32)


def extract_mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 13,
                 n_fft: int = 512, hop_length: int = 160) -> np.ndarray:
    """
    Compute MFCCs using numpy (no librosa dependency).
    Returns (T, n_mfcc) array.
    """
    # Pre-emphasis
    pre_emph = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Frame the signal
    frame_len = n_fft
    frames = []
    for start in range(0, len(pre_emph) - frame_len, hop_length):
        frame = pre_emph[start:start + frame_len]
        frames.append(frame)
    if not frames:
        return np.zeros((1, n_mfcc), dtype=np.float32)

    frames = np.stack(frames)  # (T, frame_len)

    # Hamming window
    window = np.hamming(frame_len)
    frames = frames * window

    # Power spectrum
    mag = np.abs(np.fft.rfft(frames, n=n_fft))
    power = (mag ** 2) / n_fft

    # Mel filterbank
    n_mels = 40
    low_freq_mel = 0
    high_freq_mel = 2595 * np.log10(1 + (sr / 2) / 700)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, n_mels + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fbank[m - 1, k] = (k - bin_points[m - 1]) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fbank[m - 1, k] = (bin_points[m + 1] - k) / (f_m_plus - f_m)

    filter_banks = np.dot(power, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)

    # DCT for MFCCs
    num_ceps = n_mfcc
    mfcc = np.zeros((len(frames), num_ceps), dtype=np.float32)
    for n in range(num_ceps):
        mfcc[:, n] = np.sum(
            filter_banks * np.cos(np.pi * n / n_mels * (np.arange(1, n_mels + 1) - 0.5)),
            axis=1
        )

    return mfcc.astype(np.float32)


def audio_features_for_window(audio: np.ndarray, sr: int,
                               t_start: float, t_end: float) -> np.ndarray:
    """
    Extract 26-dim audio feature vector for a time window.
    Returns: [mean(13 MFCCs), std(13 MFCCs)] = 26 dims
    """
    s = int(t_start * sr)
    e = int(t_end * sr)
    segment = audio[s:e]
    if len(segment) < 160:
        return np.zeros(26, dtype=np.float32)

    # Normalize
    seg_max = np.abs(segment).max()
    if seg_max > 0:
        segment = segment / seg_max

    mfcc = extract_mfcc(segment, sr)  # (T, 13)
    feat = np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)])  # 26
    return feat.astype(np.float32)


# -------------------------------------------------
# Speech activity from words XML
# -------------------------------------------------

def load_speech_segments(participant: str, session: str = SESSION) -> List[Tuple[float, float]]:
    """
    Parse words XML and return list of (start_time, end_time) speaking intervals.
    Filters out punctuation-only tokens.
    """
    words_file = WORDS_DIR / f"{session}.{participant}.words.xml"
    if not words_file.exists():
        return []

    tree = ET.parse(words_file)
    root = tree.getroot()

    segments = []
    for elem in root:
        tag = elem.tag.replace(f"{{{NITE_NS}}}", "")
        if tag in ("w", "vocalsound", "nonvocalSound"):
            start = elem.get("starttime")
            end = elem.get("endtime")
            punc = elem.get("punc", "false")
            if start is not None and end is not None:
                s, e = float(start), float(end)
                if e > s and punc != "true":
                    segments.append((s, e))
    return segments


def speaking_ratio_in_window(segments: List[Tuple[float, float]],
                              t_start: float, t_end: float) -> float:
    """
    Compute the fraction of [t_start, t_end] covered by speech segments.
    """
    window_duration = t_end - t_start
    if window_duration <= 0:
        return 0.0

    covered = 0.0
    for (s, e) in segments:
        overlap_start = max(s, t_start)
        overlap_end   = min(e, t_end)
        if overlap_end > overlap_start:
            covered += (overlap_end - overlap_start)

    return min(covered / window_duration, 1.0)


# -------------------------------------------------
# Video feature extraction (same as DAiSEE pipeline)
# -------------------------------------------------

def _landmark_to_np(lm_list, img_w: int, img_h: int) -> np.ndarray:
    arr = np.zeros((478, 3), dtype=np.float32)
    for i, lm in enumerate(lm_list.landmark):
        arr[i, 0] = lm.x * img_w
        arr[i, 1] = lm.y * img_h
        arr[i, 2] = lm.z * img_w
    return arr


def _head_pose_from_landmarks(lm: np.ndarray) -> Tuple[float, float, float]:
    nose_tip  = lm[1, :2]
    l_eye     = lm[33, :2]
    r_eye     = lm[263, :2]
    chin      = lm[152, :2]

    eye_center = (l_eye + r_eye) / 2.0
    eye_vec    = r_eye - l_eye
    roll       = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))

    eye_chin_mid_y = (eye_center[1] + chin[1]) / 2.0
    pitch_offset   = nose_tip[1] - eye_chin_mid_y
    face_height    = chin[1] - eye_center[1] + 1e-6
    pitch          = math.degrees(math.atan2(pitch_offset, face_height))

    yaw_offset = nose_tip[0] - eye_center[0]
    face_width = (r_eye[0] - l_eye[0]) + 1e-6
    yaw        = math.degrees(math.atan2(yaw_offset, face_width))

    return float(yaw), float(pitch), float(roll)


def _inter_landmark_distances(lm: np.ndarray) -> np.ndarray:
    return np.array([np.linalg.norm(lm[i, :2] - lm[j, :2]) for i, j in LANDMARK_PAIRS], dtype=np.float32)


def video_features_for_window(cap: cv2.VideoCapture, fps: float,
                               t_start: float, t_end: float,
                               face_mesh) -> Optional[np.ndarray]:
    """
    Extract 136-dim video feature vector for a time window [t_start, t_end].
    """
    start_frame = int(t_start * fps)
    end_frame   = int(t_end   * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_yaw, frame_pitch, frame_roll, frame_dists = [], [], [], []
    frame_idx = start_frame

    while frame_idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Sample every 3rd frame to speed up processing
        if (frame_idx - start_frame) % 3 != 0:
            continue

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            lm = _landmark_to_np(results.multi_face_landmarks[0], w, h)
            yaw, pitch, roll = _head_pose_from_landmarks(lm)
            dists = _inter_landmark_distances(lm)

            frame_yaw.append(yaw)
            frame_pitch.append(pitch)
            frame_roll.append(roll)
            frame_dists.append(dists)

    if not frame_yaw:
        return None

    yaw_a   = np.array(frame_yaw)
    pitch_a = np.array(frame_pitch)
    roll_a  = np.array(frame_roll)
    dists_a = np.stack(frame_dists)

    pose_feats = np.array([
        yaw_a.mean(), yaw_a.std(),
        pitch_a.mean(), pitch_a.std(),
        roll_a.mean(), roll_a.std(),
    ], dtype=np.float32)

    dist_feats = np.concatenate([dists_a.mean(axis=0), dists_a.std(axis=0)])

    return np.concatenate([pose_feats, dist_feats]).astype(np.float32)  # 136


# -------------------------------------------------
# Engagement label derivation
# -------------------------------------------------

def derive_engagement_label(speaking_ratio: float, head_motion: float) -> int:
    """
    Map speaking ratio and head motion magnitude to 0-3 engagement label.
    Thresholds calibrated to match DAiSEE label distribution (mostly 2-3).
    """
    # Normalize head_motion to [0,1] range (empirically set threshold at 15 deg std)
    motion_score = min(head_motion / 15.0, 1.0)

    combined = 0.6 * speaking_ratio + 0.4 * motion_score

    if combined >= 0.65:
        return 3
    elif combined >= 0.35:
        return 2
    elif combined >= 0.10:
        return 1
    else:
        return 0


# -------------------------------------------------
# Main pipeline
# -------------------------------------------------

def preprocess_ami_session(window_sec: float = 30.0, debug: bool = False):
    log.info(f"{'='*60}")
    log.info(f"Processing AMI session: {SESSION}")
    log.info(f"Window size: {window_sec}s")
    log.info(f"{'='*60}")

    # Determine total meeting duration from any headset
    headset_0 = AUDIO_DIR / f"{SESSION}.Headset-0.wav"
    sr, audio_ref = load_wav(headset_0)
    total_duration = len(audio_ref) / sr
    log.info(f"Meeting duration: {total_duration:.1f}s ({total_duration/60:.1f} min)")

    windows = [(t, min(t + window_sec, total_duration))
               for t in np.arange(0, total_duration - window_sec * 0.5, window_sec)]
    log.info(f"Windows: {len(windows)}")

    out_dir = OUT_BASE / SESSION
    out_dir.mkdir(parents=True, exist_ok=True)

    all_manifest = []

    for participant, mapping in PARTICIPANTS.items():
        log.info(f"\n--- Participant {participant} ---")

        # Load audio
        headset_idx = mapping["headset"]
        wav_path = AUDIO_DIR / f"{SESSION}.Headset-{headset_idx}.wav"
        sr, audio = load_wav(wav_path)
        log.info(f"Loaded audio: {wav_path.name} ({len(audio)/sr:.1f}s)")

        # Load speech segments
        speech_segs = load_speech_segments(participant)
        log.info(f"Speech segments: {len(speech_segs)}")

        # Open video
        closeup_idx = mapping["closeup"]
        video_path = VIDEO_DIR / f"{SESSION}.Closeup{closeup_idx}.avi"
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        log.info(f"Opened video: {video_path.name} @ {fps:.1f} fps")

        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        ) as face_mesh:

            for w_idx, (t_start, t_end) in enumerate(tqdm(windows, desc=f"[{participant}]", unit="win")):
                win_id = f"{participant}_{w_idx:03d}"
                out_npz = out_dir / f"{win_id}.npz"

                if out_npz.exists():
                    # Load cached to get label
                    cached = np.load(str(out_npz))
                    label = int(cached["label"])
                    all_manifest.append({
                        "session": SESSION, "participant": participant,
                        "window_idx": w_idx, "t_start": t_start, "t_end": t_end,
                        "label": label, "npz": str(out_npz), "status": "cached"
                    })
                    continue

                # Audio features
                audio_feat = audio_features_for_window(audio, sr, t_start, t_end)  # 26

                # Speaking ratio
                speak_ratio = speaking_ratio_in_window(speech_segs, t_start, t_end)

                # Video features
                video_feat = video_features_for_window(cap, fps, t_start, t_end, face_mesh)  # 136 or None

                if video_feat is None:
                    video_feat = np.zeros(136, dtype=np.float32)

                # Head motion magnitude = std of yaw
                head_motion = float(video_feat[1])  # yaw_std at index 1

                # Derive label
                label = derive_engagement_label(speak_ratio, head_motion)

                # Combined feature: 136 (video) + 26 (audio) + 1 (speaking_ratio) = 163
                combined_feat = np.concatenate([
                    video_feat,
                    audio_feat,
                    np.array([speak_ratio], dtype=np.float32),
                ])

                np.savez_compressed(
                    str(out_npz),
                    features=combined_feat,
                    video_features=video_feat,
                    audio_features=audio_feat,
                    speaking_ratio=np.array(speak_ratio, dtype=np.float32),
                    label=np.array(label, dtype=np.int64),
                )

                all_manifest.append({
                    "session": SESSION, "participant": participant,
                    "window_idx": w_idx, "t_start": round(t_start, 2), "t_end": round(t_end, 2),
                    "label": label, "npz": str(out_npz), "status": "ok",
                    "speak_ratio": round(speak_ratio, 3),
                    "feature_dim": int(combined_feat.shape[0]),
                })

                if debug:
                    log.info(f"  [{participant}] win={w_idx} t=[{t_start:.0f}s-{t_end:.0f}s] "
                             f"speak={speak_ratio:.3f} motion={head_motion:.2f} label={label}")

        cap.release()
        log.info(f"[{participant}] done â€” {len([m for m in all_manifest if m['participant']==participant])} windows")

    return all_manifest


def save_manifest(manifest: List[dict]):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / "ami_manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info(f"AMI manifest saved: {path} ({len(manifest)} entries)")

    from collections import Counter
    label_dist = dict(sorted(Counter(m["label"] for m in manifest).items()))
    log.info(f"Label distribution: {label_dist}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess AMI dataset")
    parser.add_argument("--window-sec", type=float, default=30.0,
                        help="Window size in seconds (default: 30)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    log.info("AMI Preprocessing Pipeline")
    log.info(f"AMI root   : {AMI_ROOT}")
    log.info(f"Output base: {OUT_BASE}")

    t0 = time.time()
    manifest = preprocess_ami_session(window_sec=args.window_sec, debug=args.debug)
    save_manifest(manifest)

    elapsed = time.time() - t0
    log.info(f"\nTotal elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    log.info("AMI preprocessing complete.")


if __name__ == "__main__":
    main()

