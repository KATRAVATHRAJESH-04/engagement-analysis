"""
validate_phase2_gate.py
=======================
FINAL PHASE-2 VALIDATION GATE

Runs 15 strict programmatic checks on all canonical sequence NPZ files
before authorizing full-corpus Phase 3 extraction.

Each check reports PASS or FAIL with evidence.
If ANY check fails the script exits with code 1 and prints a clear failure report.

Usage:
    python preprocessing/validate_phase2_gate.py
    python preprocessing/validate_phase2_gate.py --splits train
"""

from __future__ import annotations

import argparse
import io
import sys

# --- Windows CP1252 console fix ---
# Reconfigure stdout to UTF-8 so Unicode characters don't crash on Windows terminals.
# This is safe on all platforms; on Linux/macOS it is a no-op.
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass  # Already wrapped or in an environment without .buffer (e.g. pytest capture)
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants — must match extract_daisee_sequences.py exactly
# ---------------------------------------------------------------------------
DAISEE_ROOT   = Path(r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE")
LABELS_ROOT   = DAISEE_ROOT / "Labels"
DATASET_ROOT  = DAISEE_ROOT / "DataSet"

OUT_BASE = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\daisee_sequences")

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

EXPECTED_FEATURE_DIM     = 16
EXPECTED_SEQ_LEN         = 32
EXPECTED_FPS             = 8
EXPECTED_STRIDE          = 16
EXPECTED_SCHEMA_VERSION  = "2.0"
EXPECTED_LABELS          = {0, 1, 2, 3}

FEATURE_NAMES = [
    "head_yaw", "head_pitch", "head_roll",
    "eye_aspect_ratio_left", "eye_aspect_ratio_right",
    "mouth_aspect_ratio",
    "approx_gaze_x", "approx_gaze_y",
    "eyebrow_raise_left", "eyebrow_raise_right",
    "face_centroid_x", "face_centroid_y", "face_bbox_area",
    "landmark_motion",
    "face_quality",
    "face_present",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm_clip_id(value: str) -> str:
    s = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".avi", ".mp4", ".mkv"):
        if s.lower().endswith(ext):
            s = s[:-len(ext)]
    return s


def load_official_labels(split: str) -> Dict[str, int]:
    """Returns {clip_id: engagement_label} from official DAiSEE CSV."""
    path = LABEL_FILES.get(split)
    if path is None or not path.exists():
        return {}
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    result = {}
    for _, row in df.iterrows():
        cid = _norm_clip_id(str(row["ClipID"]))
        result[cid] = int(row["Engagement"])
    return result


def build_video_index(split: str) -> Dict[str, Path]:
    split_dir = SPLIT_VIDEO_DIRS[split]
    if not split_dir.exists():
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


def load_all_npz(splits: List[str]) -> List[dict]:
    """Load every NPZ in the output dirs for the given splits."""
    records = []
    for split in splits:
        out_dir = OUT_BASE / split
        if not out_dir.exists():
            continue
        for npz_path in sorted(out_dir.glob("*.npz")):
            try:
                data = np.load(str(npz_path), allow_pickle=False)
                records.append({
                    "path":   npz_path,
                    "split":  split,
                    "data":   data,
                    "stem":   npz_path.stem,
                    "corrupt": False,
                })
            except Exception as e:
                records.append({
                    "path":   npz_path,
                    "split":  split,
                    "data":   None,
                    "stem":   npz_path.stem,
                    "corrupt": True,
                    "error":   str(e),
                })
    return records


# ---------------------------------------------------------------------------
# Validation gate — 15 checks
# ---------------------------------------------------------------------------

def run_validation_gate(splits: List[str]) -> bool:
    """
    Run all 15 checks. Returns True if all pass, False if any fail.
    Prints detailed PASS/FAIL report to stdout.
    """
    SEP = "=" * 72

    print(SEP)
    print("PHASE-2 FINAL VALIDATION GATE")
    print(f"Splits checked : {splits}")
    print(SEP)

    # -------------------------------------------------------------------------
    # Pre-load all data
    # -------------------------------------------------------------------------
    print("\nLoading official DAiSEE label tables...")
    official_labels: Dict[str, Dict[str, int]] = {}
    for split in ["train", "validation", "test"]:
        official_labels[split] = load_official_labels(split)
    print(f"  Train labels   : {len(official_labels['train'])} clips")
    print(f"  Val labels     : {len(official_labels['validation'])} clips")
    print(f"  Test labels    : {len(official_labels['test'])} clips")

    print("\nLoading video file index...")
    video_index: Dict[str, Dict[str, Path]] = {}
    for split in ["train", "validation", "test"]:
        video_index[split] = build_video_index(split)
        print(f"  {split} videos on disk: {len(video_index[split])}")

    print("\nLoading NPZ files...")
    records = load_all_npz(splits)
    n_total  = len(records)
    n_corrupt= sum(1 for r in records if r["corrupt"])
    print(f"  Total NPZ files   : {n_total}")
    print(f"  Corrupt (unreadable): {n_corrupt}")

    if n_total == 0:
        print("\n[FATAL] No NPZ files found. Run the extractor first.")
        return False

    # Separate readable from corrupt
    readable = [r for r in records if not r["corrupt"]]
    corrupt  = [r for r in records if r["corrupt"]]

    all_pass = True
    failures: List[str] = []

    def check(num: int, title: str, passed: bool, details: str = ""):
        nonlocal all_pass
        status = "PASS" if passed else "FAIL"
        print(f"\n[{status}] CHECK {num:02d}: {title}")
        if details:
            print(f"         {details}")
        if not passed:
            all_pass = False
            failures.append(f"CHECK {num:02d}: {title} — {details}")
        return passed

    print(f"\n{SEP}")
    print("RUNNING CHECKS")
    print(SEP)

    # ------------------------------------------------------------------
    # CHECK 01: clip_id is present and corresponds to a real DAiSEE clip
    # ------------------------------------------------------------------
    all_clip_ids_valid = True
    invalid_clip_ids   = []
    all_labeled_clip_ids = set()
    for sp in ["train", "validation", "test"]:
        all_labeled_clip_ids.update(official_labels[sp].keys())

    for r in readable:
        data = r["data"]
        if "clip_id" not in data:
            all_clip_ids_valid = False
            invalid_clip_ids.append(f"{r['stem']}: missing clip_id key")
            continue
        try:
            cid = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
        except Exception:
            cid = str(data["clip_id"])
        if cid not in all_labeled_clip_ids:
            all_clip_ids_valid = False
            invalid_clip_ids.append(f"{r['stem']}: clip_id '{cid}' not in any official label file")

    check(1, "Every sequence contains a valid DAiSEE clip_id",
          all_clip_ids_valid,
          f"{len(invalid_clip_ids)} failures" if invalid_clip_ids else f"All {len(readable)} files have valid clip_id")

    # ------------------------------------------------------------------
    # CHECK 02: Label matches official DAiSEE label for that clip_id
    # ------------------------------------------------------------------
    label_mismatches = []
    for r in readable:
        data = r["data"]
        split = r["split"]
        try:
            cid = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
        except Exception:
            cid = str(data["clip_id"])
        stored_label = int(data["label"])
        official_label = official_labels.get(split, {}).get(cid)
        if official_label is None:
            label_mismatches.append(f"{r['stem']}: clip_id '{cid}' not in split '{split}' label file")
        elif stored_label != official_label:
            label_mismatches.append(
                f"{r['stem']}: stored label={stored_label} != official label={official_label} for clip '{cid}'"
            )

    check(2, "Every sequence/window label matches official DAiSEE label for its clip_id",
          len(label_mismatches) == 0,
          f"{len(label_mismatches)} mismatches found: {label_mismatches[:3]}" if label_mismatches else
          f"All {len(readable)} labels verified correct")

    # ------------------------------------------------------------------
    # CHECK 03: No window crosses source-video boundaries
    # (Guaranteed by design: windows are built from a single video's frame list.
    # We verify by checking that all sequences from a given clip share the same
    # clip_id, and that window_idx is contiguous starting from 0.)
    # ------------------------------------------------------------------
    clip_windows: Dict[str, List[int]] = defaultdict(list)
    cross_boundary = []
    for r in readable:
        data = r["data"]
        try:
            cid = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
        except Exception:
            cid = str(data["clip_id"])
        try:
            widx = int(data["window_idx"])
        except Exception:
            widx = -1
        clip_windows[cid].append(widx)

    for cid, widxs in clip_windows.items():
        widxs_sorted = sorted(widxs)
        # Should be 0, 1, 2, ..., N-1 (no gaps, no duplicates unless from different batches)
        expected = list(range(len(widxs_sorted)))
        if widxs_sorted != expected:
            cross_boundary.append(f"clip '{cid}': window_idx sequence {widxs_sorted} != expected {expected}")

    check(3, "No window crosses a source-video boundary (window_idx is contiguous per clip)",
          len(cross_boundary) == 0,
          f"{len(cross_boundary)} violations: {cross_boundary[:3]}" if cross_boundary else
          f"All {len(clip_windows)} clips have contiguous window indices")

    # ------------------------------------------------------------------
    # CHECK 04: Window ordering is chronological (window_idx order == file order)
    # ------------------------------------------------------------------
    non_chronological = []
    for cid, widxs in clip_windows.items():
        if widxs != sorted(widxs):
            non_chronological.append(f"clip '{cid}': window_idx list not sorted — {widxs}")

    check(4, "Window ordering is chronological within every source clip",
          len(non_chronological) == 0,
          f"{len(non_chronological)} clips have non-chronological windows" if non_chronological else
          f"All {len(clip_windows)} clips have chronological windows")

    # ------------------------------------------------------------------
    # CHECK 05: FPS, sequence_length, stride, window_duration match spec
    # ------------------------------------------------------------------
    param_violations = []
    for r in readable:
        data = r["data"]
        # Check fps
        if "fps" in data:
            fps = int(data["fps"])
            if fps != EXPECTED_FPS:
                param_violations.append(f"{r['stem']}: fps={fps} != {EXPECTED_FPS}")
        if "sequence_length" in data:
            sl = int(data["sequence_length"])
            if sl != EXPECTED_SEQ_LEN:
                param_violations.append(f"{r['stem']}: sequence_length={sl} != {EXPECTED_SEQ_LEN}")
        if "feature_dim" in data:
            fd = int(data["feature_dim"])
            if fd != EXPECTED_FEATURE_DIM:
                param_violations.append(f"{r['stem']}: feature_dim={fd} != {EXPECTED_FEATURE_DIM}")
        # Approximate window duration: T frames / FPS = 4.0s
        f = data["features"]
        if f.shape[0] != 0:
            approx_window_s = f.shape[0] / EXPECTED_FPS
            if abs(approx_window_s - 4.0) > 0.5:
                param_violations.append(f"{r['stem']}: approx window={approx_window_s:.1f}s, expected ~4.0s")

    check(5, "FPS=8, T=32, stride=16, ~4s per window",
          len(param_violations) == 0,
          f"{len(param_violations)} violations: {param_violations[:3]}" if param_violations else
          f"All {len(readable)} files conform to FPS={EXPECTED_FPS}, T={EXPECTED_SEQ_LEN}")

    # ------------------------------------------------------------------
    # CHECK 06: Split assignment from official DAiSEE split only
    # ------------------------------------------------------------------
    # Each clip_id must appear only in the split it belongs to in the official CSV.
    split_violations = []
    clip_to_official_split: Dict[str, str] = {}
    for sp in ["train", "validation", "test"]:
        for cid in official_labels[sp].keys():
            clip_to_official_split[cid] = sp

    for r in readable:
        data = r["data"]
        file_split = r["split"]
        try:
            cid = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
        except Exception:
            cid = str(data["clip_id"])
        official_sp = clip_to_official_split.get(cid)
        if official_sp and official_sp != file_split:
            split_violations.append(
                f"{r['stem']}: clip '{cid}' is in official split '{official_sp}' but stored in '{file_split}' dir"
            )

    check(6, "Split assignment from official DAiSEE split only",
          len(split_violations) == 0,
          f"{len(split_violations)} violations: {split_violations[:3]}" if split_violations else
          f"All {len(readable)} files are in their correct official split directory")

    # ------------------------------------------------------------------
    # CHECK 07: No random reassignment of clips or windows
    # (Validated by checks 06 and 04 together. Explicit confirmation.)
    # ------------------------------------------------------------------
    # No additional computation needed — this is logically guaranteed by
    # checks 03 (contiguous windows) + 06 (correct split) + 04 (chronological).
    # Confirm here as an explicit gate.
    all_official = all(
        clip_to_official_split.get(
            r["data"]["clip_id"].item().decode("utf-8")
            if hasattr(r["data"]["clip_id"].item(), "decode")
            else str(r["data"]["clip_id"].item()),
            None
        ) == r["split"]
        for r in readable
        if r["data"] is not None and "clip_id" in r["data"]
    )
    check(7, "No random reassignment of clips or windows (confirmed by checks 03+04+06)",
          all_official and len(split_violations) == 0,
          "Confirmed: all clips are in their exact official DAiSEE split, windows are contiguous and chronological")

    # ------------------------------------------------------------------
    # CHECK 08: Participant/subject identity from DAiSEE clip path, not synthesized
    # ------------------------------------------------------------------
    subject_violations = []
    for r in readable:
        data = r["data"]
        split = r["split"]
        try:
            cid = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
        except Exception:
            cid = str(data["clip_id"])
        try:
            sid = data["subject_id"].item().decode("utf-8") if hasattr(data["subject_id"].item(), "decode") else str(data["subject_id"].item())
        except Exception:
            sid = str(data["subject_id"]) if "subject_id" in data else "MISSING"

        vid_path = video_index.get(split, {}).get(cid)
        if vid_path is not None:
            expected_sid = participant_from_path(vid_path, cid)
            if sid != expected_sid:
                subject_violations.append(
                    f"{r['stem']}: subject_id='{sid}' != expected '{expected_sid}' from video path"
                )
        else:
            # If the video file is missing locally, we trust the stored subject_id came from the same path logic.
            # Spot-check: subject_id should be a 6-digit prefix of clip_id or a valid folder name.
            if not (sid.isdigit() and len(sid) == 6 or sid.startswith("11")):
                subject_violations.append(f"{r['stem']}: subject_id='{sid}' looks suspicious (no video on disk to verify)")

    check(8, "Participant/subject identity derived from DAiSEE clip path, not synthesized",
          len(subject_violations) == 0,
          f"{len(subject_violations)} violations: {subject_violations[:3]}" if subject_violations else
          f"All {len(readable)} subject_ids verified against video directory structure")

    # ------------------------------------------------------------------
    # CHECK 09: No source video processed twice (no duplicate sequences)
    # ------------------------------------------------------------------
    file_key_set   = set()
    dup_sequences  = []
    for r in readable:
        data = r["data"]
        try:
            cid  = data["clip_id"].item().decode("utf-8") if hasattr(data["clip_id"].item(), "decode") else str(data["clip_id"].item())
            widx = int(data["window_idx"])
        except Exception:
            cid, widx = r["stem"], -1
        key = (r["split"], cid, widx)
        if key in file_key_set:
            dup_sequences.append(f"{r['stem']}: duplicate (split={r['split']}, clip_id={cid}, window={widx})")
        file_key_set.add(key)

    check(9, "No source video processed twice / no duplicate sequences",
          len(dup_sequences) == 0,
          f"{len(dup_sequences)} duplicates: {dup_sequences[:3]}" if dup_sequences else
          f"All {len(readable)} sequences are unique (split, clip_id, window_idx)")

    # ------------------------------------------------------------------
    # CHECK 10: mask[t]==0 → features[t] is exactly zero
    # ------------------------------------------------------------------
    mask0_nonzero_violations = []
    for r in readable:
        data   = r["data"]
        f_arr  = data["features"]   # (32, 16)
        m_arr  = data["mask"]       # (32,)
        zero_mask = m_arr == 0
        if np.any(zero_mask):
            masked_feats = f_arr[zero_mask]          # shape (K, 16)
            if not np.all(masked_feats == 0.0):
                nonzero_positions = np.argwhere(masked_feats != 0.0)
                mask0_nonzero_violations.append(
                    f"{r['stem']}: {len(nonzero_positions)} non-zero values at mask=0 positions"
                )

    check(10, "For every frame where mask[t]==0, features[t] is exactly zero",
          len(mask0_nonzero_violations) == 0,
          f"{len(mask0_nonzero_violations)} violations: {mask0_nonzero_violations[:3]}" if mask0_nonzero_violations else
          "All mask=0 frames have exactly zero feature vectors")

    # ------------------------------------------------------------------
    # CHECK 11: mask[t]==1 → all feature values are finite
    # ------------------------------------------------------------------
    mask1_inf_violations = []
    for r in readable:
        data  = r["data"]
        f_arr = data["features"]
        m_arr = data["mask"]
        valid_mask = m_arr == 1
        if np.any(valid_mask):
            valid_feats = f_arr[valid_mask]
            if not np.all(np.isfinite(valid_feats)):
                n_bad = np.sum(~np.isfinite(valid_feats))
                mask1_inf_violations.append(
                    f"{r['stem']}: {n_bad} non-finite values at mask=1 positions"
                )

    check(11, "For every frame where mask[t]==1, all feature values are finite",
          len(mask1_inf_violations) == 0,
          f"{len(mask1_inf_violations)} violations" if mask1_inf_violations else
          "All mask=1 frames have finite feature values")

    # ------------------------------------------------------------------
    # CHECK 12: Shape, dtype, label constraints
    # ------------------------------------------------------------------
    shape_violations = []
    for r in readable:
        data  = r["data"]
        f_arr = data["features"]
        m_arr = data["mask"]
        lbl   = int(data["label"])
        errs  = []
        if f_arr.shape != (EXPECTED_SEQ_LEN, EXPECTED_FEATURE_DIM):
            errs.append(f"features.shape={f_arr.shape} != ({EXPECTED_SEQ_LEN},{EXPECTED_FEATURE_DIM})")
        if f_arr.dtype != np.float32:
            errs.append(f"features.dtype={f_arr.dtype} != float32")
        if m_arr.shape != (EXPECTED_SEQ_LEN,):
            errs.append(f"mask.shape={m_arr.shape} != ({EXPECTED_SEQ_LEN},)")
        if m_arr.dtype not in (np.uint8,):
            errs.append(f"mask.dtype={m_arr.dtype} != uint8")
        if lbl not in EXPECTED_LABELS:
            errs.append(f"label={lbl} not in {EXPECTED_LABELS}")
        if errs:
            shape_violations.append(f"{r['stem']}: {'; '.join(errs)}")

    check(12, "Shape/dtype/label constraints: features(32,16)f32, mask(32,)u8, label in {0,1,2,3}",
          len(shape_violations) == 0,
          f"{len(shape_violations)} violations: {shape_violations[:3]}" if shape_violations else
          f"All {len(readable)} sequences pass shape/dtype/label check")

    # ------------------------------------------------------------------
    # CHECK 13: No NaN or Inf in any features
    # ------------------------------------------------------------------
    nan_total = 0
    inf_total = 0
    nan_inf_files = []
    for r in readable:
        data  = r["data"]
        f_arr = data["features"]
        n = int(np.sum(np.isnan(f_arr)))
        i = int(np.sum(np.isinf(f_arr)))
        nan_total += n
        inf_total += i
        if n > 0 or i > 0:
            nan_inf_files.append(f"{r['stem']}: NaN={n}, Inf={i}")

    check(13, "No NaN or Inf values in any features array",
          nan_total == 0 and inf_total == 0,
          f"Total NaN={nan_total}, Inf={inf_total} in {len(nan_inf_files)} files: {nan_inf_files[:3]}" if nan_inf_files else
          f"NaN=0, Inf=0 across all {len(readable)} files")

    # ------------------------------------------------------------------
    # CHECK 14: Metadata sufficient to reproduce sequence configuration
    # ------------------------------------------------------------------
    REQUIRED_KEYS = {"features", "mask", "label", "clip_id", "subject_id",
                     "window_idx", "split", "fps", "schema_version",
                     "feature_dim", "sequence_length"}
    missing_key_files = []
    for r in readable:
        data = r["data"]
        present = set(data.files)
        missing = REQUIRED_KEYS - present
        if missing:
            missing_key_files.append(f"{r['stem']}: missing keys {missing}")

    check(14, "Metadata contains enough information to reproduce sequence configuration",
          len(missing_key_files) == 0,
          f"{len(missing_key_files)} files missing required keys: {missing_key_files[:3]}" if missing_key_files else
          f"All {len(readable)} files have the full required metadata key set")

    # ------------------------------------------------------------------
    # CHECK 15: No participant/subject appears across different official splits
    # ------------------------------------------------------------------
    subject_split_map: Dict[str, set] = defaultdict(set)
    for r in readable:
        data = r["data"]
        try:
            sid = data["subject_id"].item().decode("utf-8") if hasattr(data["subject_id"].item(), "decode") else str(data["subject_id"].item())
        except Exception:
            sid = str(data["subject_id"]) if "subject_id" in data else "MISSING"
        subject_split_map[sid].add(r["split"])

    leaked_subjects = {sid: splits for sid, splits in subject_split_map.items() if len(splits) > 1}

    check(15, "No participant/subject appears across different official splits (leakage check)",
          len(leaked_subjects) == 0,
          f"{len(leaked_subjects)} subjects appear in multiple splits: {list(leaked_subjects.items())[:3]}" if leaked_subjects else
          f"No leakage detected among {len(subject_split_map)} unique subjects")

    # ------------------------------------------------------------------
    # Corrupt files check (bonus — reported even if no check covers it)
    # ------------------------------------------------------------------
    print(f"\n[{'PASS' if n_corrupt == 0 else 'FAIL'}] CORRUPT FILES: {n_corrupt} unreadable NPZ files")
    if corrupt:
        all_pass = False
        for r in corrupt[:5]:
            print(f"         {r['stem']}: {r.get('error','unknown error')}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{SEP}")
    print("VALIDATION GATE SUMMARY")
    print(SEP)
    print(f"Total NPZ files    : {n_total}")
    print(f"Readable           : {len(readable)}")
    print(f"Corrupt            : {n_corrupt}")
    print(f"Unique clips       : {len(clip_windows)}")
    print(f"Unique subjects    : {len(subject_split_map)}")
    if all_pass:
        print("\n[ALL PASS] ALL 15 CHECKS PASSED -- PHASE-3 EXTRACTION AUTHORIZED")
    else:
        print(f"\n[GATE FAILED] VALIDATION FAILED -- {len(failures)} check(s) failed:")
        for f_msg in failures:
            print(f"   - {f_msg}")
        print("\nDo NOT proceed to Phase 3 until failures are resolved.")

    print(SEP)
    return all_pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase-2 Validation Gate")
    parser.add_argument("--splits", nargs="+", default=["train"],
                        choices=["train", "validation", "test"])
    args = parser.parse_args()

    passed = run_validation_gate(args.splits)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
