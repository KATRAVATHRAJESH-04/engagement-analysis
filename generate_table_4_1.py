import matplotlib
import matplotlib.pyplot as plt
import shutil
from pathlib import Path

# Configure matplotlib for academic publication quality
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
plt.rcParams['mathtext.fontset'] = 'stix'

# Table 4.1 Data: Dataset Attribute Table for DAiSEE & YoomX Canonical Representation
table_data = [
    # Category 1: Raw DAiSEE Metadata Attributes
    ["Metadata", "ClipID", "String (10-char)", "N/A", "Unique video identifier; encodes 6-digit Subject ID, session, and clip index.", "Identifier"],
    ["Metadata", "SubjectID", "String (6-digit)", "N/A", "Participant identifier used for strictly disjoint cross-split partitioning.", "Grouping"],
    ["Metadata", "Duration", "Numeric (Float)", "10.0 s", "Duration of raw video recording across all annotated sessions.", "Temporal Extent"],
    ["Metadata", "Raw Frame Rate", "Numeric (Integer)", "30 FPS", "Native webcam capture frame rate (approx. 300 raw frames per video).", "Sampling"],
    ["Metadata", "Resolution", "Spatial Tuple", "Up to 1080p", "Video dimensions (1920x1080, 1280x720, or 640x480).", "Spatial Resolution"],
    
    # Category 2: Ground Truth Affective State Labels
    ["Annotation", "Engagement", "Ordinal Categorical", "{0, 1, 2, 3}", "Primary Target: 0 (Very Low), 1 (Low), 2 (High), 3 (Very High).", "Target Label"],
    ["Annotation", "Boredom", "Ordinal Categorical", "{0, 1, 2, 3}", "Affective dimension annotating boredom intensity level.", "Auxiliary Label"],
    ["Annotation", "Confusion", "Ordinal Categorical", "{0, 1, 2, 3}", "Affective dimension annotating confusion / uncertainty level.", "Auxiliary Label"],
    ["Annotation", "Frustration", "Ordinal Categorical", "{0, 1, 2, 3}", "Affective dimension annotating participant frustration level.", "Auxiliary Label"],
    
    # Category 3: Processed Sequence Contract
    ["Sequence", "Target FPS", "Numeric (Integer)", "8 FPS", "Subsampled temporal frame rate via decimation for real-time efficiency.", "Sampling Rate"],
    ["Sequence", "Seq Length (T)", "Numeric (Integer)", "32 frames", "Sliding window sequence length corresponding to approx. 4.0 seconds.", "Temporal Window"],
    ["Sequence", "Stride", "Numeric (Integer)", "16 frames", "Sliding window stride (approx. 2.0 s step), yielding 5 windows per clip.", "Window Step"],
    
    # Category 4: 16-D Canonical Facial Feature Attributes
    ["Feature F0", "head_yaw", "Float32 (Degrees)", "[-90°, +90°]", "Head rotation around vertical axis via solvePnP; detects looking away.", "Visual Attention"],
    ["Feature F1", "head_pitch", "Float32 (Degrees)", "[-90°, +90°]", "Head elevation / nod angle; detects upward gaze vs looking down at desk.", "Head Gesture"],
    ["Feature F2", "head_roll", "Float32 (Degrees)", "[-90°, +90°]", "Lateral head tilt angle; reflects resting posture and attentive tilt.", "Head Posture"],
    ["Feature F3-F4", "EAR_left / EAR_right", "Float32 (Ratio)", "[0.0, 1.0]", "Eye Aspect Ratio (EAR); monitors blink rate, eye openness, drowsiness.", "Ocular Dynamic"],
    ["Feature F5", "mouth_aspect_ratio", "Float32 (Ratio)", "[0.0, 1.0]", "Mouth Aspect Ratio (MAR); detects yawning, speaking, active articulation.", "Oral Dynamic"],
    ["Feature F6-F7", "approx_gaze_x / y", "Float32 (Offset)", "[-1.0, +1.0]", "Normalized iris center displacement relative to corners; screen focus proxy.", "Gaze Direction"],
    ["Feature F8-F9", "eyebrow_raise_l / r", "Float32 (Ratio)", "[0.0, 1.0]", "Eyebrow elevation normalized by facial height; expresses alertness/surprise.", "Affective Expression"],
    ["Feature F10-11", "face_centroid_x / y", "Float32 (Coord)", "[0.0, 1.0]", "Normalized bounding-box centroid; tracks participant camera positioning.", "Spatial Tracking"],
    ["Feature F12", "face_bbox_area", "Float32 (Ratio)", "[0.0, 1.0]", "Bounding-box screen area proportion; serves as depth/distance proxy.", "Proximity Proxy"],
    ["Feature F13", "landmark_motion", "Float32 (Velocity)", "[0.0, 1.0]", "Inter-frame landmark Euclidean displacement; captures fidgeting/stillness.", "Kinetic Energy"],
    ["Feature F14", "face_quality", "Float32 (Score)", "[0.0, 1.0]", "FaceMesh tracking confidence and geometric validity score.", "Quality Metric"],
    ["Feature F15", "face_present", "Binary Flag", "{0.0, 1.0}", "Face detection indicator; enforces masked attention (0 = masked zero).", "Attention Mask"]
]

col_labels = ["Category", "Attribute Name", "Data Type", "Value / Range", "Semantic Description & Measurement Methodology", "Operational Role"]

fig, ax = plt.subplots(figsize=(15.5, 11.2), dpi=300)
ax.axis('off')

# Render Academic Table
table = ax.table(
    cellText=table_data,
    colLabels=col_labels,
    loc='center',
    cellLoc='left',
    colColours=['#1a365d'] * 6
)

table.auto_set_font_size(False)
table.set_fontsize(8.6)
table.scale(1.0, 1.35)

# Styling header and cells
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('#cccccc')
    cell.set_linewidth(0.6)
    if row == 0:
        cell.set_text_props(color='white', fontweight='bold', ha='center', fontsize=9.2)
        cell.set_facecolor('#1f4e79')
        cell.set_height(0.045)
    else:
        # Alternating row colors
        if row % 2 == 1:
            cell.set_facecolor('#f9fbfd')
        else:
            cell.set_facecolor('#ffffff')
        
        # Center-align specific columns
        if col in [0, 2, 3, 5]:
            cell.set_text_props(ha='center')
        if col == 1:
            cell.set_text_props(fontweight='bold', color='#111111')

# Set column widths
col_widths = [0.10, 0.15, 0.13, 0.11, 0.38, 0.13]
for row in range(len(table_data) + 1):
    for col in range(len(col_widths)):
        table[(row, col)].set_width(col_widths[col])

# Title and Caption
plt.title("Table 4.1: Dataset Attribute Table",
          fontsize=15.0, fontweight='bold', pad=25, color='#111111')

note_text = (
    "Note: Table 4.1 summarizes the complete attribute inventory for the DAiSEE benchmark and the YoomX feature engineering pipeline.\n"
    "The 16 facial behavioural attributes (F0–F15) are extracted frame-by-frame via MediaPipe FaceMesh and packaged into [32, 16] sequences for the VideoTemporalTransformer."
)
plt.figtext(0.5, 0.02, note_text, ha='center', fontsize=8.4, style='italic', color='#333333',
            bbox=dict(boxstyle='square,pad=0.5', facecolor='#fafafa', edgecolor='#d0d0d0', linewidth=0.7))

plt.subplots_adjust(bottom=0.08, top=0.93, left=0.03, right=0.97)

out_png = r'c:\Users\ASUS\OneDrive\Desktop\major-project\Table_4.1_Dataset_Attribute_Table.png'
plt.savefig(out_png, dpi=300, facecolor='white', edgecolor='none')
print('Table 4.1 PNG saved successfully to:', out_png)

# Copy to artifact folder
artifact_dir = Path(r'C:\Users\ASUS\.gemini\antigravity\brain\ff33f5d0-a8c5-41ee-8af2-38ceeb0bdb1b')
if artifact_dir.exists():
    shutil.copy2(out_png, artifact_dir / 'Table_4.1_Dataset_Attribute_Table.png')
    print('Copied to artifact path.')
