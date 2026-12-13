"""
inspect_datasets.py - Recursively inspect DAiSEE and AMI dataset structures,
validate actual paths, file types, counts, and metadata, and produce dataset_inventory.json.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List

DAISEE_ROOT = Path(r"C:\Users\ASUS\Downloads\DAiSEE")
AMI_ROOT = Path(r"C:\AMI")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a", ".wma"}
ANNOTATION_EXTS = {".csv", ".xml", ".json", ".txt", ".rttm", ".tsv", ".lab"}

def inspect_tree(root: Path, max_depth: int = 4) -> Dict[str, Any]:
    if not root.exists():
        return {"exists": False, "error": "Path does not exist"}
    
    structure = {}
    total_files = 0
    total_dirs = 0
    
    videos = []
    audios = []
    annotations = []
    others = []
    
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        depth = len(rel_dir.parts)
        total_dirs += len(dirnames)
        
        for f in filenames:
            total_files += 1
            full_path = Path(dirpath) / f
            ext = full_path.suffix.lower()
            
            if ext in VIDEO_EXTS:
                videos.append(str(full_path))
            elif ext in AUDIO_EXTS:
                audios.append(str(full_path))
            elif ext in ANNOTATION_EXTS:
                annotations.append(str(full_path))
            else:
                others.append(str(full_path))

    return {
        "exists": True,
        "root": str(root),
        "total_files": total_files,
        "total_dirs": total_dirs,
        "video_count": len(videos),
        "audio_count": len(audios),
        "annotation_count": len(annotations),
        "other_count": len(others),
        "videos": videos,
        "audios": audios,
        "annotations": annotations,
        "others": others[:50],  # sample
    }

def summarize_dataset(name: str, inspection: Dict[str, Any]) -> Dict[str, Any]:
    if not inspection.get("exists", False):
        return {"name": name, "exists": False, "error": inspection.get("error")}
    
    videos = inspection["videos"]
    audios = inspection["audios"]
    annotations = inspection["annotations"]
    
    # Analyze video directory groupings
    video_dirs = sorted(list(set(str(Path(v).parent) for v in videos)))
    audio_dirs = sorted(list(set(str(Path(a).parent) for a in audios)))
    annot_dirs = sorted(list(set(str(Path(an).parent) for an in annotations)))
    
    # Extensions
    video_exts = sorted(list(set(Path(v).suffix.lower() for v in videos)))
    audio_exts = sorted(list(set(Path(a).suffix.lower() for a in audios)))
    annot_exts = sorted(list(set(Path(an).suffix.lower() for an in annotations)))
    
    return {
        "name": name,
        "exists": True,
        "root": inspection["root"],
        "video_count": len(videos),
        "audio_count": len(audios),
        "annotation_count": len(annotations),
        "video_extensions": video_exts,
        "audio_extensions": audio_exts,
        "annotation_extensions": annot_exts,
        "video_directories": video_dirs[:15],
        "total_video_directories": len(video_dirs),
        "audio_directories": audio_dirs[:15],
        "total_audio_directories": len(audio_dirs),
        "annotation_directories": annot_dirs[:15],
        "total_annotation_directories": len(annot_dirs),
        "sample_videos": videos[:10],
        "sample_audios": audios[:10],
        "sample_annotations": annotations[:10],
    }

def main():
    print("=" * 70)
    print("DATASET DISCOVERY & INSPECTION")
    print("=" * 70)
    
    print(f"\n[1/2] Inspecting DAiSEE at: {DAISEE_ROOT}")
    daisee_raw = inspect_tree(DAISEE_ROOT)
    daisee_summary = summarize_dataset("DAiSEE", daisee_raw)
    
    print(f"[2/2] Inspecting AMI at: {AMI_ROOT}")
    ami_raw = inspect_tree(AMI_ROOT)
    ami_summary = summarize_dataset("AMI", ami_raw)
    
    inventory = {
        "DAiSEE": daisee_summary,
        "AMI": ami_summary,
    }
    
    # Write inventory report to engagement-ai/reports/dataset_inventory.json
    out_path = Path(r"c:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai\reports\dataset_inventory.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)
    print(f"\nSaved inventory report to: {out_path}")
    
    # Detailed Console Output
    print("\n" + "=" * 70)
    print("DAiSEE INVENTORY SUMMARY")
    print("=" * 70)
    print(f"Exists: {daisee_summary['exists']}")
    if daisee_summary['exists']:
        print(f"Root: {daisee_summary['root']}")
        print(f"Videos Found: {daisee_summary['video_count']} (Formats: {daisee_summary['video_extensions']})")
        print(f"Audio Files Found: {daisee_summary['audio_count']} (Formats: {daisee_summary['audio_extensions']})")
        print(f"Annotations Found: {daisee_summary['annotation_count']} (Formats: {daisee_summary['annotation_extensions']})")
        print(f"Video Directories ({daisee_summary['total_video_directories']}):")
        for d in daisee_summary['video_directories'][:5]:
            print(f"  - {d}")
        if daisee_summary['total_video_directories'] > 5:
            print(f"  ... and {daisee_summary['total_video_directories'] - 5} more")
        print(f"Annotation Directories ({daisee_summary['total_annotation_directories']}):")
        for d in daisee_summary['annotation_directories']:
            print(f"  - {d}")
        print("Sample Annotations:")
        for a in daisee_summary['sample_annotations']:
            print(f"  - {a}")
        print("Sample Videos:")
        for v in daisee_summary['sample_videos'][:5]:
            print(f"  - {v}")
    else:
        print(f"ERROR: {daisee_summary.get('error')}")

    print("\n" + "=" * 70)
    print("AMI INVENTORY SUMMARY")
    print("=" * 70)
    print(f"Exists: {ami_summary['exists']}")
    if ami_summary['exists']:
        print(f"Root: {ami_summary['root']}")
        print(f"Videos Found: {ami_summary['video_count']} (Formats: {ami_summary['video_extensions']})")
        print(f"Audio Files Found: {ami_summary['audio_count']} (Formats: {ami_summary['audio_extensions']})")
        print(f"Annotations Found: {ami_summary['annotation_count']} (Formats: {ami_summary['annotation_extensions']})")
        print(f"Video Directories ({ami_summary['total_video_directories']}):")
        for d in ami_summary['video_directories'][:5]:
            print(f"  - {d}")
        if ami_summary['total_video_directories'] > 5:
            print(f"  ... and {ami_summary['total_video_directories'] - 5} more")
        print(f"Audio Directories ({ami_summary['total_audio_directories']}):")
        for d in daisee_summary['audio_directories'][:5] if False else ami_summary['audio_directories'][:5]:
            print(f"  - {d}")
        print(f"Annotation Directories ({ami_summary['total_annotation_directories']}):")
        for d in ami_summary['annotation_directories'][:5]:
            print(f"  - {d}")
        print("Sample Annotations:")
        for a in ami_summary['sample_annotations'][:5]:
            print(f"  - {a}")
        print("Sample Audios:")
        for a in ami_summary['sample_audios'][:5]:
            print(f"  - {a}")
        print("Sample Videos:")
        for v in ami_summary['sample_videos'][:5]:
            print(f"  - {v}")
    else:
        print(f"ERROR: {ami_summary.get('error')}")

if __name__ == "__main__":
    main()
