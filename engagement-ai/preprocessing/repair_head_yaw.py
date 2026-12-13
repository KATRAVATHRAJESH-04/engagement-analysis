"""
repair_head_yaw.py
==================
Deterministic head_yaw branch-flip repair script.
Scans all 18,090 canonical NPZ files in data/processed/daisee_sequences/train/
and normalizes head_yaw on valid frames (mask == 1) to eliminate the 180°
solvePnP reflection branch flip.

Correction:
  if yaw > 90.0:  yaw -= 180.0
  if yaw < -90.0: yaw += 180.0
  otherwise leave unchanged.

Preserves:
  - All other 15 features unmodified
  - Features shape (32, 16), dtype float32
  - Mask shape (32,), dtype uint8, strictly {0, 1}
  - Masked frames (mask == 0) remain strictly zero vectors
  - All metadata keys and dtypes
  - Atomic write via .tmp.npz + os.replace
"""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import numpy as np

# Windows stdout fix
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass

TRAIN_NPZ_DIR = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\data\processed\daisee_sequences\train")


def main():
    print("=" * 80)
    print("DETERMINISTIC HEAD_YAW REPAIR SCRIPT")
    print("=" * 80)
    print(f"Target directory: {TRAIN_NPZ_DIR}")

    npz_files = sorted(TRAIN_NPZ_DIR.glob("*.npz"))
    n_total = len(npz_files)
    print(f"Total NPZ files found: {n_total}")

    if n_total == 0:
        print("[ERROR] No NPZ files found.")
        sys.exit(1)

    files_scanned = 0
    files_changed = 0
    yaw_changed_count = 0
    yaw_unchanged_count = 0
    nan_count = 0
    inf_count = 0

    min_before = float("inf")
    max_before = float("-inf")
    min_after = float("inf")
    max_after = float("-inf")

    t0 = time.time()

    for i, p in enumerate(npz_files):
        with np.load(p, allow_pickle=False) as d:
            data_dict = {k: d[k] for k in d.files}

        features = np.copy(data_dict["features"])
        mask = data_dict["mask"]

        # Integrity checks
        if np.any(np.isnan(features)):
            nan_count += int(np.sum(np.isnan(features)))
        if np.any(np.isinf(features)):
            inf_count += int(np.sum(np.isinf(features)))

        valid_idx = np.where(mask == 1)[0]
        zero_idx = np.where(mask == 0)[0]

        file_modified = False

        if len(valid_idx) > 0:
            for idx in valid_idx:
                raw_yaw = float(features[idx, 0])
                if raw_yaw < min_before:
                    min_before = raw_yaw
                if raw_yaw > max_before:
                    max_before = raw_yaw

                if raw_yaw > 90.0:
                    corrected_yaw = raw_yaw - 180.0
                    features[idx, 0] = np.float32(corrected_yaw)
                    yaw_changed_count += 1
                    file_modified = True
                elif raw_yaw < -90.0:
                    corrected_yaw = raw_yaw + 180.0
                    features[idx, 0] = np.float32(corrected_yaw)
                    yaw_changed_count += 1
                    file_modified = True
                else:
                    corrected_yaw = raw_yaw
                    yaw_unchanged_count += 1

                if corrected_yaw < min_after:
                    min_after = corrected_yaw
                if corrected_yaw > max_after:
                    max_after = corrected_yaw

        # Ensure masked frames remain strictly zero
        if len(zero_idx) > 0:
            features[zero_idx] = 0.0

        files_scanned += 1

        if file_modified:
            files_changed += 1
            data_dict["features"] = features

            # Atomic write
            tmp_p = p.with_name(p.stem + ".tmp.npz")
            np.savez_compressed(tmp_p, **data_dict)
            os.replace(tmp_p, p)

        if (i + 1) % 2500 == 0 or (i + 1) == n_total:
            elapsed = time.time() - t0
            print(f"  [{i + 1:5d}/{n_total}] Scanned | Changed files: {files_changed:,d} | Yaw changed: {yaw_changed_count:,d} | Elapsed: {elapsed:.1f}s")

    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print("REPAIR SUMMARY REPORT")
    print("=" * 80)
    print(f"Files scanned            : {files_scanned:,d}")
    print(f"Files changed            : {files_changed:,d} ({files_changed / files_scanned * 100:.2f}%)")
    print(f"Yaw values changed       : {yaw_changed_count:,d}")
    print(f"Yaw values unchanged     : {yaw_unchanged_count:,d}")
    print(f"Total valid frames       : {yaw_changed_count + yaw_unchanged_count:,d}")
    print(f"NaN count                : {nan_count}")
    print(f"Inf count                : {inf_count}")
    print(f"Head yaw min before      : {min_before:.5f}°")
    print(f"Head yaw max before      : {max_before:.5f}°")
    print(f"Head yaw min after       : {min_after:.5f}°")
    print(f"Head yaw max after       : {max_after:.5f}°")
    print(f"Total time elapsed       : {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
