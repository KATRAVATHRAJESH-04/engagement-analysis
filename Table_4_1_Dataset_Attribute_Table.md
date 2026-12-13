# Table 4.1: Dataset Attribute Table

### Dataset Attribute Inventory & Canonical Feature Representation for YoomX

| Category | Attribute Name | Data Type | Value / Range | Semantic Description & Measurement Methodology | Operational Role |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Metadata** | `ClipID` | String (10-char) | N/A | Unique video identifier; encodes 6-digit Subject ID, session index, and clip sequence. | Primary Key |
| **Metadata** | `SubjectID` | String (6-digit) | N/A | Participant identifier used for strictly disjoint cross-split partitioning (zero subject leakage). | Subject Grouping |
| **Metadata** | `Duration` | Numeric (Float) | 10.0 s | Fixed temporal duration of raw video recording across all annotated sessions. | Temporal Scope |
| **Metadata** | `Raw Frame Rate` | Numeric (Integer) | 30 FPS | Native webcam capture frame rate ($\approx 300$ raw video frames per recorded clip). | Capture Rate |
| **Metadata** | `Resolution` | Spatial Tuple | Up to 1080p | Native webcam frame dimensions ($1920\times 1080$, $1280\times 720$, or $640\times 480$). | Spatial Resolution |
| **Annotation** | `Engagement` | Ordinal Categorical | $\{0, 1, 2, 3\}$ | **Primary Target Variable**: 0 (Very Low), 1 (Low), 2 (High), 3 (Very High). | Target Label |
| **Annotation** | `Boredom` | Ordinal Categorical | $\{0, 1, 2, 3\}$ | Affective dimension annotating participant boredom intensity level. | Auxiliary Label |
| **Annotation** | `Confusion` | Ordinal Categorical | $\{0, 1, 2, 3\}$ | Affective dimension annotating student confusion / cognitive struggle level. | Auxiliary Label |
| **Annotation** | `Frustration` | Ordinal Categorical | $\{0, 1, 2, 3\}$ | Affective dimension annotating participant frustration / negative affect level. | Auxiliary Label |
| **Sequence** | `Target FPS` | Numeric (Integer) | 8 FPS | Subsampled temporal frame rate via decimation for real-time edge processing efficiency. | Sampling Rate |
| **Sequence** | `Seq Length (T)` | Numeric (Integer) | 32 frames | Sliding window sequence length corresponding to approx. 4.0 seconds of video. | Sequence Length |
| **Sequence** | `Window Stride` | Numeric (Integer) | 16 frames | Sliding window temporal stride (approx. 2.0 s step), yielding exactly 5 windows per clip. | Window Step |
| **Feature F0** | `head_yaw` | Float32 (Degrees) | $[-90^\circ, +90^\circ]$ | Head rotation around vertical Y-axis via OpenCV `solvePnP`; detects looking away from screen. | Visual Attention |
| **Feature F1** | `head_pitch` | Float32 (Degrees) | $[-90^\circ, +90^\circ]$ | Head elevation / nod angle; detects upward gaze vs looking down at desk / keyboard. | Head Gesture |
| **Feature F2** | `head_roll` | Float32 (Degrees) | $[-90^\circ, +90^\circ]$ | Lateral head tilt angle; reflects resting posture and attentive head orientation. | Head Posture |
| **Feature F3** | `eye_aspect_ratio_left` | Float32 (Ratio) | $[0.0, 1.0]$ | Left Eye Aspect Ratio (EAR); monitors vertical eye openness, blinks, and drowsiness. | Ocular Dynamic |
| **Feature F4** | `eye_aspect_ratio_right` | Float32 (Ratio) | $[0.0, 1.0]$ | Right Eye Aspect Ratio (EAR); monitors bilateral eye openness, blinks, and fatigue. | Ocular Dynamic |
| **Feature F5** | `mouth_aspect_ratio` | Float32 (Ratio) | $[0.0, 1.0]$ | Mouth Aspect Ratio (MAR); detects yawning, speaking, and active vocal participation. | Oral Dynamic |
| **Feature F6** | `approx_gaze_x` | Float32 (Offset) | $[-1.0, +1.0]$ | Normalized iris displacement along horizontal axis; proxy for on-axis screen focus. | Gaze Tracking |
| **Feature F7** | `approx_gaze_y` | Float32 (Offset) | $[-1.0, +1.0]$ | Normalized iris displacement along vertical axis; proxy for screen vs desk gaze attention. | Gaze Tracking |
| **Feature F8** | `eyebrow_raise_left` | Float32 (Ratio) | $[0.0, 1.0]$ | Left eyebrow elevation normalized by face height; reflects alertness, surprise, or focus. | Affective Expression |
| **Feature F9** | `eyebrow_raise_right` | Float32 (Ratio) | $[0.0, 1.0]$ | Right eyebrow elevation normalized by face height; reflects affective facial dynamics. | Affective Expression |
| **Feature F10** | `face_centroid_x` | Float32 (Coord) | $[0.0, 1.0]$ | Normalized horizontal bounding-box center; tracks participant positioning within webcam view. | Spatial Positioning |
| **Feature F11** | `face_centroid_y` | Float32 (Coord) | $[0.0, 1.0]$ | Normalized vertical bounding-box center; tracks posture shifts, slouching, or upright sitting. | Postural Shift |
| **Feature F12** | `face_bbox_area` | Float32 (Ratio) | $[0.0, 1.0]$ | Bounding-box area relative to frame size; serves as distance/proximity proxy from webcam. | Proximity Proxy |
| **Feature F13** | `landmark_motion` | Float32 (Velocity) | $[0.0, 1.0]$ | Inter-frame landmark Euclidean displacement; captures facial restlessness or stillness. | Kinetic Energy |
| **Feature F14** | `face_quality` | Float32 (Score) | $[0.0, 1.0]$ | FaceMesh landmark confidence and geometric stability score. | Quality Assurance |
| **Feature F15** | `face_present` | Binary Flag | $\{0.0, 1.0\}$ | Face detection indicator; enforces zero-imputation policy and masked attention ($0 = \text{masked}$). | Attention Mask |

---

*Note: Table 4.1 summarizes the complete attribute schema for the DAiSEE dataset and the canonical feature engineering pipeline employed in the YoomX framework. Raw video streams are downsampled to 8 FPS, and MediaPipe FaceMesh (with 478 3D landmarks) extracts the 16 facial behavioural attributes ($F_0 - F_{15}$) for each frame, which are structured into chronological tensor sequences $[B, 32, 16]$ for the VideoTemporalTransformer.*
