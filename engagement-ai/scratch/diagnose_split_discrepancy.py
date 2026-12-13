import json
from pathlib import Path
import numpy as np

manifest_path = Path("splits/daisee_sequences_manifest.json")
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

# Count by split
split_counts = {}
clip_by_split = {}
for item in manifest:
    s = item.get("split")
    c = item.get("clip_id")
    split_counts[s] = split_counts.get(s, 0) + 1
    if s not in clip_by_split:
        clip_by_split[s] = set()
    clip_by_split[s].add(c)

print("Total sequences in manifest:", len(manifest))
for s, count in split_counts.items():
    print(f"  {s}: {count} seqs, {len(clip_by_split[s])} clips")

# Run the Phase 9D split logic
clips_info = {}
for item in manifest:
    cid = item["clip_id"]
    if cid not in clips_info:
        clips_info[cid] = {
            "label": item["label"],
            "subject_id": item["subject_id"],
            "split": item["split"],
        }

total_unique_clips = len(clips_info)
print(f"\nTotal unique clips across all splits in manifest: {total_unique_clips}")

label_to_clips = {0: [], 1: [], 2: [], 3: []}
for cid in sorted(clips_info.keys()):
    lbl = clips_info[cid]["label"]
    label_to_clips[lbl].append(cid)

rng = np.random.RandomState(42)
train_clips, dev_clips = [], []
for lbl in sorted(label_to_clips.keys()):
    c_list = label_to_clips[lbl]
    perm = rng.permutation(len(c_list))
    n_dev = max(1, int(round(len(c_list) * 0.1))) if len(c_list) > 1 else 0
    dev_idx = set(perm[:n_dev])
    for idx, cid in enumerate(c_list):
        if idx in dev_idx:
            dev_clips.append(cid)
        else:
            train_clips.append(cid)

print(f"\nRaw dev_clips sampled from full manifest: {len(dev_clips)} clips")
# Count how many of dev_clips belong to each split:
dev_split_counts = {}
for cid in dev_clips:
    sp = clips_info[cid]["split"]
    dev_split_counts[sp] = dev_split_counts.get(sp, 0) + 1
print(f"dev_clips breakdown by actual split: {dev_split_counts}")
print(f"dev_clips from train split: {dev_split_counts.get('train')} clips -> {dev_split_counts.get('train') * 5} sequences")

# Now if create_clip_level_dev_split is run ONLY on train split (as in Phase 4 when only train existed in manifest):
train_only_clips = {cid: info for cid, info in clips_info.items() if info["split"] == "train"}
print(f"\nPhase 4 scenario (only train in manifest: {len(train_only_clips)} clips):")
l2c_train = {0: [], 1: [], 2: [], 3: []}
for cid in sorted(train_only_clips.keys()):
    lbl = train_only_clips[cid]["label"]
    l2c_train[lbl].append(cid)

rng4 = np.random.RandomState(42)
dev_clips_phase4 = []
for lbl in sorted(l2c_train.keys()):
    c_list = l2c_train[lbl]
    perm = rng4.permutation(len(c_list))
    n_dev = max(1, int(round(len(c_list) * 0.1))) if len(c_list) > 1 else 0
    dev_idx = set(perm[:n_dev])
    for idx, cid in enumerate(c_list):
        if idx in dev_idx:
            dev_clips_phase4.append(cid)

print(f"Phase 4 dev clips: {len(dev_clips_phase4)} clips -> {len(dev_clips_phase4) * 5} sequences")
print(f"Difference: {len(dev_clips_phase4)} - {dev_split_counts.get('train')} = {len(dev_clips_phase4) - dev_split_counts.get('train')} clips")
print(f"Sequence difference: {len(dev_clips_phase4)*5} - {dev_split_counts.get('train')*5} = {len(dev_clips_phase4)*5 - dev_split_counts.get('train')*5} sequences")
