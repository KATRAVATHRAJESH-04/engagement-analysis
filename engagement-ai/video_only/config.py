"""Video-only experiment configuration."""

from pathlib import Path

SEED = 42
# 4s window / 2s stride yields ~4 windows per 10s DAiSEE clip,
# giving the GRU meaningful temporal context (vs only ~2 with 5s/5s).
WINDOW_SEC = 4.0
STRIDE_SEC = 2.0
# 8 FPS gives ~32 sampled frames per 4s window — enough for blink detection.
SAMPLE_FPS = 8.0

# DAiSEE clips are ~10s; 4s/2s yields ~4 real temporal windows per clip,
# which is much better for the GRU than the former 5s/5s (~2 windows).
DAISEE_ROOT_DEFAULT = r"C:/Users/ASUS/Downloads/DAiSEE/DAiSEE"

PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
DEBUG_DIR = OUTPUT_DIR / "debug"
MODEL_DIR = OUTPUT_DIR / "models"

# solvePnP looking-away threshold (degrees). Coarse, not a gaze tracker.
YAW_LOOKAWAY_DEG = 20.0
PITCH_LOOKAWAY_DEG = 25.0
EAR_BLINK_THRESHOLD = 0.18
APPROX_GAZE_LOOKAWAY = 0.18

# Native DAiSEE engagement is {0,1,2,3}. Do not remap into a fake taxonomy.
N_CLASSES = 4
CLASS_NAMES = ["0", "1", "2", "3"]

FEATURE_GROUPS = {
    "face_presence": [
        "face_presence",
        "face_confidence",
        "face_size",
        "bbox_cx",
        "bbox_cy",
        "missing_face_fraction",
    ],
    "head_pose": [
        "head_yaw",
        "head_pitch",
        "head_roll",
        "head_yaw_std",
        "head_pitch_std",
        "head_roll_std",
    ],
    "facial_activity": [
        "landmark_motion",
        "landmark_motion_std",
        "mouth_openness",
        "mouth_openness_std",
        "expression_activity",
    ],
    "eye_attention": [
        "eye_openness",
        "eye_openness_std",
        "blink_frequency_per_min",
        "approx_gaze_x",
        "approx_gaze_y",
        "approx_gaze_x_std",
        "approx_gaze_y_std",
        "looking_away_duration_s",
        "looking_away_fraction",
    ],
    "motion": [
        "face_movement",
        "head_movement",
        "approx_gaze_change",
        # position_jitter replaces the former duplicate frame_to_frame_activity.
        # It measures std(centroid_x) + std(centroid_y): global face translation,
        # which is distinct from landmark_motion (intra-face shape change).
        "position_jitter",
    ],
}

WINDOW_FEATURE_COLUMNS = []
for _cols in FEATURE_GROUPS.values():
    WINDOW_FEATURE_COLUMNS.extend(_cols)
