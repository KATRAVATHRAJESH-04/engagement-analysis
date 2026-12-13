"""DAiSEE indexing: real videos + genuine clip-level engagement labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class DaiseeClip:
    participant_id: str
    video_id: str
    video_path: str
    engagement_label: int  # native DAiSEE {0,1,2,3}
    boredom: Optional[int] = None
    confusion: Optional[int] = None
    frustration: Optional[int] = None
    official_split: str = "unknown"


def _norm_clip_id(value: str) -> str:
    s = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".avi", ".mp4", ".mkv"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s


def load_label_table(root: Path) -> pd.DataFrame:
    labels_dir = root / "Labels"
    csvs = list(labels_dir.glob("*.csv")) if labels_dir.is_dir() else list(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No DAiSEE label CSVs under {root}")
    csvs.sort(key=lambda p: (0 if p.name.lower().startswith("all") else 1, p.name))

    frames = []
    for path in csvs:
        name = path.name.lower()
        if name.startswith("all"):
            split = "all"
        elif "train" in name:
            split = "train"
        elif "test" in name:
            split = "test"
        elif "val" in name:
            split = "validation"
        else:
            split = "unknown"
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        df["official_split"] = split
        df["video_id"] = df["ClipID"].map(_norm_clip_id)
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    # Prefer AllLabels if present; otherwise keep first occurrence of each clip.
    all_df = all_df.drop_duplicates(subset=["video_id"], keep="first")
    return all_df


def index_videos(root: Path) -> Dict[str, Path]:
    dataset = root / "DataSet"
    search_root = dataset if dataset.is_dir() else root
    mapping: Dict[str, Path] = {}
    for ext in ("*.avi", "*.mp4", "*.mkv"):
        for p in search_root.rglob(ext):
            mapping[_norm_clip_id(p.name)] = p
    return mapping


def participant_from_path(video_path: Path, video_id: str) -> str:
    """DAiSEE subject folders are 6-digit IDs (e.g. Train/110001/clip/clip.avi).

    Using ClipID[:7] is incorrect: clips 1100011002 and 1100012001 would become
    different IDs for the same person.
    """
    parts = video_path.parts
    for i, part in enumerate(parts):
        if part in ("Train", "Test", "Validation", "train", "test", "validation"):
            if i + 1 < len(parts):
                return parts[i + 1]
    return video_id[:6]


def load_daisee_index(root: str) -> Tuple[List[DaiseeClip], dict]:
    root_p = Path(root)
    labels = load_label_table(root_p)
    videos = index_videos(root_p)

    clips: List[DaiseeClip] = []
    n_label_no_video = 0
    n_video_no_label = 0

    labeled_ids = set(labels["video_id"].tolist())
    for vid, path in videos.items():
        if vid not in labeled_ids:
            n_video_no_label += 1

    for _, row in labels.iterrows():
        vid = row["video_id"]
        path = videos.get(vid)
        if path is None:
            n_label_no_video += 1
            continue
        eng = int(row["Engagement"])
        pid = participant_from_path(path, vid)
        clips.append(
            DaiseeClip(
                participant_id=pid,
                video_id=vid,
                video_path=str(path),
                engagement_label=eng,
                boredom=int(row["Boredom"]) if "Boredom" in row and pd.notna(row["Boredom"]) else None,
                confusion=int(row["Confusion"]) if "Confusion" in row and pd.notna(row["Confusion"]) else None,
                frustration=int(row["Frustration"]) if "Frustration" in row and pd.notna(row["Frustration"]) else None,
                official_split=str(row.get("official_split", "unknown")),
            )
        )

    report = {
        "dataset": "DAiSEE",
        "root": str(root_p),
        "n_label_rows_unique_clips": int(len(labels)),
        "n_video_files": int(len(videos)),
        "n_paired_clips": int(len(clips)),
        "n_label_without_video": int(n_label_no_video),
        "n_video_without_label": int(n_video_no_label),
        "n_participants_with_video": int(len({c.participant_id for c in clips})),
        "engagement_counts": {int(k): int(v) for k, v in pd.Series([c.engagement_label for c in clips]).value_counts().sort_index().items()},
        "label_is_ground_truth": True,
        "label_granularity": "clip_level_10s",
        "label_notes": (
            "DAiSEE provides crowd-annotated Engagement in {0,1,2,3} per 10-second clip. "
            "Window features inherit this clip-level label (not independently annotated per 5s window)."
        ),
    }
    return clips, report
