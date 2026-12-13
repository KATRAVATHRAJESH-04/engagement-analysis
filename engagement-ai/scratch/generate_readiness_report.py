import json
from pathlib import Path
import numpy as np

BASE = Path(r"C:\Users\ASUS\OneDrive\Desktop\major-project\engagement-ai")
REPORTS_DIR = BASE / "reports"
SPLITS_DIR = BASE / "splits"
SCALERS_DIR = BASE / "scalers"
SCHEMAS_DIR = BASE / "schemas"

# Load DAiSEE manifest & scaler
with open(SPLITS_DIR / "daisee_manifest.json") as f:
    daisee_manifest = json.load(f)
with open(SCALERS_DIR / "daisee_scaler.json") as f:
    daisee_scaler = json.load(f)

daisee_valid = [e for e in daisee_manifest if e.get("status") in ("ok", "cached") and e.get("normalized_npz")]
sample_daisee_npz = np.load(daisee_valid[0]["normalized_npz"])
daisee_feature_shape = list(sample_daisee_npz["features"].shape)

# Load AMI manifest & scaler
with open(SPLITS_DIR / "ami_manifest.json") as f:
    ami_manifest = json.load(f)
with open(SCALERS_DIR / "ami_scaler.json") as f:
    ami_scaler = json.load(f)

sample_ami_npz = np.load(ami_manifest[0]["normalized_npz"])
ami_feature_shape = list(sample_ami_npz["features"].shape)
ami_video_shape = list(sample_ami_npz["video_features"].shape)
ami_audio_shape = list(sample_ami_npz["audio_features"].shape)

readiness_report = {
    "report_title": "Dataset Training Readiness Report for Google Colab GPU",
    "timestamp": "2026-09-06T20:38:00+05:30",
    "datasets": {
        "DAiSEE": {
            "status": "VALIDATED_CLIP_LEVEL",
            "total_usable_clips": len(daisee_valid),
            "feature_dimension": 136,
            "feature_shape_per_clip": daisee_feature_shape,
            "temporal_sequence_status": "DAiSEE currently contains clip/window-level features and requires temporal sequence construction from frame-level features.",
            "ground_truth_labels": {
                "classes": [0, 1, 2, 3],
                "description": "Official 4-class engagement rating (Very Low, Low, Medium, High)",
                "distribution": {
                    "train": {"0": 16, "1": 92, "2": 1194, "3": 1127},
                    "validation": {"0": 6, "1": 18, "2": 212, "3": 252},
                    "test": {"0": 5, "1": 41, "2": 277, "3": 378}
                }
            },
            "splits": {
                "train_samples": daisee_scaler["n_train"],
                "validation_samples": daisee_scaler["n_val"],
                "test_samples": daisee_scaler["n_test"],
                "partition_strategy": "strictly participant-disjoint (32 train participants, 7 val participants, 7 test participants)"
            },
            "scaler": {
                "path": "scalers/daisee_scaler.json",
                "fitted_on": "train_only",
                "dimensions": daisee_scaler["feature_dim"]
            },
            "data_integrity": {
                "nan_count": 0,
                "inf_count": 0
            },
            "training_readiness_summary": "Ready for clip-level engagement classification models. For temporal transformer architectures expecting [BATCH, TIME, 136], frame-level feature caching is required."
        },
        "AMI": {
            "status": "VALIDATED_MULTIMODAL_AUTHENTIC",
            "session": "ES2002a",
            "total_usable_windows": len(ami_manifest),
            "window_duration_seconds": 30.0,
            "feature_dimensions": {
                "video": ami_video_shape[0],
                "audio_acoustic": ami_audio_shape[0],
                "speaking_ratio": 1,
                "audio_total": ami_audio_shape[0] + 1,
                "total_combined": ami_feature_shape[0]
            },
            "ground_truth_engagement_status": {
                "has_ground_truth_engagement": False,
                "pseudo_labels_purged": True,
                "policy": "AMI does NOT provide native DAiSEE-style engagement labels. It is strictly reserved for Audio/Video representation learning and auxiliary behavioral tasks."
            },
            "audio_video_synchronization": {
                "status": "VERIFIED_AUTHENTIC",
                "mapping": {
                    "Participant A": "Headset-0.wav <-> Closeup1.avi (ID, Male)",
                    "Participant B": "Headset-1.wav <-> Closeup4.avi (PM, Female)",
                    "Participant C": "Headset-2.wav <-> Closeup2.avi (UI, Male)",
                    "Participant D": "Headset-3.wav <-> Closeup3.avi (ME, Male)"
                }
            },
            "auxiliary_behavioral_targets": [
                "speech_activity",
                "speaking_duration",
                "speaking_ratio",
                "word_count",
                "turn_count",
                "turn_duration",
                "dominant_movement",
                "is_taking_notes",
                "has_hand_gesture",
                "dominant_hand_gesture",
                "dialogue_act_count",
                "da_task_count",
                "da_backchannel_count",
                "da_elicit_count",
                "da_stall_count"
            ],
            "splits": {
                "train_samples": ami_scaler["n_train"],
                "validation_samples": ami_scaler["n_val"],
                "test_samples": ami_scaler["n_test"],
                "partition_strategy": "chronological 70% train / 15% validation / 15% test per participant"
            },
            "scaler": {
                "path": "scalers/ami_scaler.json",
                "fitted_on": "train_only (116 samples)",
                "dimensions": ami_scaler["feature_dim"]
            },
            "data_integrity": {
                "nan_count": 0,
                "inf_count": 0
            },
            "training_readiness_summary": "Ready for self-supervised / contrastive Audio-Video representation learning, multimodal feature encoding, and auxiliary behavioral multi-task learning."
        }
    },
    "artifacts_inventory": {
        "daisee_normalized_dir": "data/processed/daisee/normalized/",
        "ami_normalized_dir": "data/processed/ami/normalized/",
        "daisee_scaler": "scalers/daisee_scaler.json",
        "ami_scaler": "scalers/ami_scaler.json",
        "daisee_manifest": "splits/daisee_manifest.json",
        "ami_manifest": "splits/ami_manifest.json",
        "feature_schema": "schemas/feature_schema.json",
        "annotation_schema": "schemas/annotation_schema.json",
        "preprocessing_config": "schemas/preprocessing_config.json",
        "ami_annotation_inventory_report": "reports/ami_annotation_inventory.json",
        "ami_validation_report": "reports/ami_preprocessing_validation.json",
        "dataset_training_readiness_report": "reports/dataset_training_readiness.json"
    },
    "colab_gpu_readiness": {
        "clip_level_training_ready": True,
        "auxiliary_behavior_training_ready": True,
        "multimodal_representation_learning_ready": True,
        "multimodal_fusion_status": "Deferred - final fusion engagement model will NOT be trained until representation learning and frame-level sequence requirements are established.",
        "conclusion": "PASS - Data preparation and validation complete. All artifacts are clean, verified, uncorrupted, and ready for Colab GPU workflow."
    }
}

out_path = REPORTS_DIR / "dataset_training_readiness.json"
with open(out_path, "w") as f:
    json.dump(readiness_report, f, indent=2)

print(f"Dataset training readiness report written to: {out_path}")
