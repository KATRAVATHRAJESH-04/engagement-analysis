"""Run the isolated video-only DAiSEE experiment.

Example:
  python -m engagement-ai.video_only.run_experiment --max-clips-per-subject 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# `engagement-ai` contains a hyphen, so it is not an importable package name.
# Put that folder on sys.path and import `video_only`.
_PKG_PARENT = Path(__file__).resolve().parent.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

from video_only.config import (  # noqa: E402
    DAISEE_ROOT_DEFAULT,
    FEATURE_GROUPS,
    MODEL_DIR,
    OUTPUT_DIR,
    SAMPLE_FPS,
    SEED,
    STRIDE_SEC,
    WINDOW_FEATURE_COLUMNS,
    WINDOW_SEC,
)
from video_only.daisee import load_daisee_index
from video_only.extract import extract_dataset
from video_only.realtime import simulate_realtime
from video_only.split import assign_split, participant_split, print_split_report
from video_only.train_eval import (
    clip_level_from_window_model,
    run_ablations,
    train_static,
    train_temporal,
)
from video_only.visualize import render_debug_video, save_debug_stills


def _json_ok(obj):
    return json.loads(json.dumps(obj, default=str))


def dataset_suitability() -> dict:
    return {
        "DAiSEE": {
            "video": "Yes — webcam clips of learners (~10s, typically 30 FPS)",
            "annotations": "Boredom, Engagement, Confusion, Frustration on {0,1,2,3} per clip",
            "direct_engagement_ground_truth": True,
            "suitable_for_this_experiment": True,
            "reason": "Only dataset in this project with video + crowd-sourced engagement labels.",
        },
        "AMI Meeting Corpus": {
            "video": "Meeting room video exists in the full corpus, but this project currently indexes WAV/audio",
            "annotations": "Dialogue acts / summaries; not engagement scores",
            "direct_engagement_ground_truth": False,
            "suitable_for_this_experiment": False,
            "reason": "No engagement ground truth; video not used in current loaders.",
        },
        "MELD": {
            "video": "TV-show utterance clips exist in full release; not required for emotion CSV",
            "annotations": "Emotion and sentiment, not engagement",
            "direct_engagement_ground_truth": False,
            "suitable_for_this_experiment": False,
            "reason": "Labels are emotion/sentiment. Any engagement score would be a PROXY LABEL.",
        },
        "recommended": "DAiSEE",
    }


def main():
    parser = argparse.ArgumentParser(description="YoomX video-only engagement experiment")
    parser.add_argument("--daisee-root", default=DAISEE_ROOT_DEFAULT)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument(
        "--max-clips-per-subject",
        type=int,
        default=8,
        help="Cap clips per participant (default 8 for a tractable first run; 0 = use all videos).",
    )
    parser.add_argument("--skip-debug", action="store_true")
    parser.add_argument("--skip-realtime", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("YoomX VIDEO-ONLY experiment")
    print("Modalities used: VIDEO only. No audio/text/chat/interaction.")
    print("=" * 72)

    clips, index_report = load_daisee_index(args.daisee_root)
    print(json.dumps(index_report, indent=2))
    if not clips:
        report = {
            "scientifically_valid": False,
            "reason": (
                "Video engagement cannot currently be scientifically validated with this configuration "
                "because no labeled DAiSEE video files were found. Labels exist, but paired .avi/.mp4 "
                "files are required."
            ),
            "smallest_fix": "Place DAiSEE clips under DataSet/Train|Test|Validation/<SubjectID>/<ClipID>/<ClipID>.avi",
            "index": index_report,
            "dataset_suitability": dataset_suitability(),
        }
        (out_dir / "video_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report["reason"])
        return 2

    per_subj = None if args.max_clips_per_subject == 0 else args.max_clips_per_subject
    df = extract_dataset(
        clips,
        max_clips=args.max_clips,
        max_clips_per_subject=per_subj,
        seed=SEED,
    )
    if df.empty:
        print("No windows extracted from video.")
        return 2

    feature_dim = len(WINDOW_FEATURE_COLUMNS)
    n_windows = len(df)
    n_videos = df["video_id"].nunique()
    n_participants = df["participant_id"].nunique()
    example = df.iloc[0]
    print("\nTemporal extraction (real windows, not reshaped vectors):")
    print(f"  number of frames (example clip): {example['clip_n_frames']}")
    print(f"  FPS (example clip):              {example['clip_fps']}")
    print(f"  window duration:                 {WINDOW_SEC}s")
    print(f"  stride:                          {STRIDE_SEC}s")
    print(f"  windows in example clip:         {example['n_windows_in_clip']}")
    print(f"  feature dimension:               {feature_dim}")
    print(f"  total windows:                   {n_windows} from {n_videos} videos / {n_participants} participants")
    print(f"  sample FPS used:                 {SAMPLE_FPS}")

    sets = participant_split(df["participant_id"].unique().tolist(), seed=SEED)
    split_info = print_split_report(sets)
    df = assign_split(df, sets)

    csv_path = out_dir / "video_features.csv"
    export_cols = [
        "participant_id",
        "video_id",
        "timestamp",
        "window_id",
        "split",
        "face_presence",
        "face_confidence",
        "face_size",
        "bbox_cx",
        "bbox_cy",
        "head_yaw",
        "head_pitch",
        "head_roll",
        "eye_openness",
        "blink_frequency_per_min",
        "approx_gaze_x",
        "approx_gaze_y",
        "looking_away_duration_s",
        "landmark_motion",
        "expression_activity",
        "face_movement",
        "head_movement",
        "approx_gaze_change",
        "position_jitter",          # replaces frame_to_frame_activity (was duplicate)
        "engagement_label",
        "label_is_proxy",
        "approx_gaze_is_calibrated",
    ]
    df[[c for c in export_cols if c in df.columns]].to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    static_res = train_static(df, WINDOW_FEATURE_COLUMNS, seed=SEED)
    temporal_res = train_temporal(df, WINDOW_FEATURE_COLUMNS, seed=SEED)
    ablations = run_ablations(df, seed=SEED)

    logreg = static_res["models"].get("logreg")
    clip_metrics = None
    if logreg is not None:
        clip_metrics = clip_level_from_window_model(
            logreg, df, WINDOW_FEATURE_COLUMNS, static_res["normalizer"]
        )

    static_acc = static_res["metrics"].get("logreg", {}).get("accuracy")
    temporal_acc = temporal_res.get("metrics", {}).get("gru", {}).get("accuracy")
    temporal_helps = None
    if static_acc is not None and temporal_acc is not None:
        temporal_helps = bool(temporal_acc > static_acc + 1e-6)

    eval_path = out_dir / "video_evaluation_results.json"
    evaluation = {
        "mode": "OFFLINE_DATASET_EVALUATION",
        "target": {
            "name": "DAiSEE Engagement",
            "type": "classification",
            "classes": [0, 1, 2, 3],
            "label_is_proxy": False,
            "label_granularity": "clip_level (inherited by 5s windows)",
        },
        "split": split_info,
        "static_window_level": static_res["metrics"],
        "static_clip_level_logreg": clip_metrics,
        "temporal_clip_level": temporal_res.get("metrics"),
        "temporal_improves_over_static_logreg": temporal_helps,
        "static_logreg_accuracy": static_acc,
        "temporal_gru_accuracy": temporal_acc,
        "ablations_logreg": ablations,
        "feature_groups": FEATURE_GROUPS,
        "normalization": static_res["normalizer"].to_dict(),
        "notes": [
            "Gaze features are uncalibrated approximations from iris landmarks.",
            "DAiSEE Test/Validation video folders may be absent; split is participant-level over videos actually present.",
            "Window labels equal the clip's engagement annotation; they are not independently labeled 5-second slices.",
        ],
    }
    eval_path.write_text(json.dumps(_json_ok(evaluation), indent=2), encoding="utf-8")
    print(f"Wrote {eval_path}")

    debug_paths = []
    realtime_rows = []
    test_df = df[df["split"] == "test"]
    demo_clip = None
    if len(test_df):
        demo_clip = test_df.sort_values("face_presence", ascending=False).iloc[0]

    if not args.skip_debug and demo_clip is not None:
        stills = save_debug_stills(demo_clip["video_path"])
        pred = None
        if logreg is not None:
            X = static_res["normalizer"].transform(pd.DataFrame([demo_clip]))
            pred = int(logreg.predict(X)[0])
        dbg = render_debug_video(
            demo_clip["video_path"],
            prediction_text=f"offline pred class={pred}  true={demo_clip['engagement_label']}",
            feature_text=f"yaw={demo_clip['head_yaw']:.1f} presence={demo_clip['face_presence']:.2f}",
        )
        debug_paths = stills + [str(dbg)]
        print("Debug artifacts:", debug_paths)

    if not args.skip_realtime and demo_clip is not None and logreg is not None:
        print("\n--- REAL-TIME DEMONSTRATION (not a validation result) ---")
        for i, row in enumerate(
            simulate_realtime(
                demo_clip["video_path"],
                str(demo_clip["participant_id"]),
                logreg,
                static_res["normalizer"],
                WINDOW_FEATURE_COLUMNS,
            )
        ):
            print(
                f"Participant: {row['participant_id']}  Time: {row['time']}  "
                f"Engagement: {row['engagement_class']}  Confidence: {row['confidence']}"
            )
            realtime_rows.append(row)
            if i >= 3:
                break
        # Save realtime demonstration to a dedicated file.
        # Clearly labelled as NOT a scientific validation result.
        (out_dir / "realtime_demonstration.json").write_text(
            json.dumps(
                {
                    "mode": "REALTIME_DEMONSTRATION",
                    "scientifically_validated": False,
                    "disclaimer": (
                        "This file is a sequential windowing demonstration only. "
                        "It is NOT a scientific validation result. "
                        "Scientific evaluation is in video_evaluation_results.json."
                    ),
                    "rows": realtime_rows,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"Wrote {out_dir / 'realtime_demonstration.json'}  [DEMO ONLY — not validated]")

    n_seq = temporal_res.get("metrics", {}).get("gru", {}).get("sequence_length_mean")
    valid = bool(n_videos >= 10 and n_participants >= 6 and static_acc is not None)
    validity_reason = None
    if n_participants < 6:
        validity_reason = (
            "Video engagement cannot currently be scientifically validated with this configuration "
            f"because only {n_participants} participants have video on disk (need a held-out test set)."
        )
    elif index_report["n_paired_clips"] == 0:
        validity_reason = (
            "Video engagement cannot currently be scientifically validated with this configuration "
            "because labeled videos were not paired."
        )

    dataset_report = {
        "recommended_dataset": "DAiSEE",
        "dataset_suitability": dataset_suitability(),
        "index": index_report,
        "extraction": {
            "window_sec": WINDOW_SEC,
            "stride_sec": STRIDE_SEC,
            "sample_fps": SAMPLE_FPS,
            "feature_dimension": feature_dim,
            "n_windows": int(n_windows),
            "n_videos": int(n_videos),
            "n_participants": int(n_participants),
            "example_clip_n_frames": int(example["clip_n_frames"]),
            "example_clip_fps": float(example["clip_fps"]),
            "example_clip_n_windows": int(example["n_windows_in_clip"]),
            "synthetic_features": False,
            "random_features": False,
            "label_derived_features": False,
            "gaze_claim": "approximate uncalibrated iris offset, not precise gaze",
        },
        "split": split_info,
        "ground_truth": {
            "column": "Engagement",
            "values": [0, 1, 2, 3],
            "proxy": False,
        },
        "debug_artifacts": debug_paths,
        "realtime_demonstration": {
            "is_scientific_validation": False,
            "n_emitted_windows": len(realtime_rows),
            "rows": realtime_rows[:8],
        },
        "scientifically_valid_video_only_experiment": valid and validity_reason is None,
        "validity_caveats": [
            "Official DAiSEE test/validation videos may be missing; we split the available subjects.",
            "5s windows share the 10s clip label.",
            f"Temporal sequence length is typically ~{n_seq} windows/clip (short for GRU).",
            "Class imbalance: DAiSEE engagement is dominated by classes 2 and 3.",
        ],
        "blocker": validity_reason,
        "smallest_change_if_invalid": "Download remaining DAiSEE Test and Validation video packs so more subjects can be held out.",
        "output_files": {
            "video_features.csv": str(csv_path),
            "video_dataset_report.json": str(out_dir / "video_dataset_report.json"),
            "video_evaluation_results.json": str(eval_path),
            "realtime_demonstration.json": str(out_dir / "realtime_demonstration.json"),
        },
    }
    (out_dir / "video_dataset_report.json").write_text(json.dumps(_json_ok(dataset_report), indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'video_dataset_report.json'}")
    print("\nStatic logreg accuracy (window, test participants):", static_acc)
    print("Temporal GRU accuracy (clip, test participants):", temporal_acc)
    print("Temporal improves static:", temporal_helps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
