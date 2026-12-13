# YoomX Video Engagement Pipeline — Comprehensive Audit Report

**Date:** 2026-09-07  
**Auditor:** Senior AI/ML & Computer Vision Engineer  
**System Under Review:** YoomX Video Conferencing Platform (Next.js frontend, Node.js/Socket.IO backend, FastAPI Engagement AI service)

---

## 1. Current Architecture Overview

The existing YoomX project is structured as a multi-tier real-time video conferencing application:

1. **Frontend (`/`, `components/`, `hooks/`, `providers/`):**
   - **Framework:** Next.js 14 (App Router, React 18, TypeScript).
   - **WebRTC Implementation:** Mesh peer-to-peer WebRTC via native `RTCPeerConnection` with STUN servers (`providers/WebRTCContext.tsx`).
   - **Computer Vision:** Client-side `@mediapipe/face_mesh` loaded via dynamic import in `hooks/useVideoFeatures.ts`.
   - **Signaling & Engagement Hook:** `hooks/useEngagement.ts` connects to the Node.js backend via `socket.io-client`. It periodically emits features (`engagement:features`) and listens for broadcast updates (`engagement:update`).
   - **UI Components:** `components/MeetingRoom.tsx`, `components/EngagementPanel.tsx`, `components/VideoTile.tsx`, and `components/EngagementDebugPanel.tsx`.

2. **Signaling & Backend Server (`server/`):**
   - **Framework:** Node.js, Express, TypeScript, Socket.IO.
   - **Socket Handler:** `server/src/socket/engagementHandler.ts` maintains a room-level map of participant features and triggers batch evaluation every 2.5 seconds (`ENGAGEMENT_INTERVAL_MS`).
   - **AI Client Service:** `server/src/services/EngagementService.ts` executes HTTP requests to the Python FastAPI AI service at `http://localhost:8002/predict-engagement` (with a 3.5-second timeout and fallback handling).

3. **Engagement AI Service (`engagement-ai/`):**
   - **Framework:** FastAPI, Uvicorn, PyTorch, ONNX Runtime.
   - **Endpoints:** `GET /health`, `GET /model-info`, `POST /predict-engagement`.
   - **Model Inference:** `engagement-ai/app/inference.py` supports ONNX and PyTorch checkpoints.

---

## 2. Existing Engagement Pipeline Trace

The current live pipeline follows this data path:

```
Participant Webcam
       ↓
<video> element in useVideoFeatures.ts
       ↓
MediaPipe FaceMesh (CDN / npm)
       ↓
useVideoFeatures: Extracts 10 scalar features (facePresent, headYaw, headPitch, etc.)
       ↓
useEngagement: Combines video + audio + text + interaction every 2.5s
       ↓
Socket.IO emit ('engagement:features')
       ↓
server/src/socket/engagementHandler.ts
       ↓
server/src/services/EngagementService.ts (HTTP POST :8002/predict-engagement)
       ↓
FastAPI (app/main.py -> app/preprocessing.py -> app/inference.py)
       ↓
Multimodal Transformer (3 classes: LOW, MEDIUM, HIGH)
       ↓
Response to Server -> Socket.IO broadcast ('engagement:update')
       ↓
useEngagement -> EngagementPanel & VideoTile UI
```

---

## 3. Critical Problems Discovered

During this audit, multiple fundamental scientific and engineering issues were uncovered:

### A. Synthetic Fallback & Heuristic Score Fabrication
- In `hooks/useVideoFeatures.ts` (lines 304–343): `computePixelDiffFallback` was implemented to synthesize facial metrics when FaceMesh was uninitialized or slow. If brightness > 10, it assumed a face was present with heuristic `faceConfidence: 0.75` and `eyeOpenness: 0.5`.
- In `app/preprocessing.py` & `app/inference.py`: missing modalities or failed detections were imputed with default values, leading to ungrounded scores rather than an honest `face_unavailable` or `unavailable` status.

### B. Mismatched Feature Dimensions (Live vs. Training vs. AMI)
- **Live Extractor (`useVideoFeatures.ts`):** Produces a 10-dimensional scalar vector (`facePresent, faceConfidence, headYaw, headPitch, headRoll, gazeX, gazeY, eyeOpenness, faceVisibility, activity`).
- **Previous DAiSEE Script (`preprocessing/preprocess_daisee.py`):** Derived a 136-dimensional vector consisting of 6 head pose stats (mean/std) + 130 landmark distance stats (mean/std of 65 inter-landmark distances) aggregated across the entire 10-second clip.
- **Previous Multimodal Config (`configs/feature_schema_v1.json`):** Expected a 23-dimensional multimodal vector (video 10, audio 5, text 4, interaction 4).
- **AMI Multimodal Data (`schemas/feature_schema.json`):** Expected a 163-dimensional vector (136 video + 27 audio).
- **Conclusion:** There was NO alignment between the training feature extractor and the live feature extractor.

### C. Absence of True Temporal Sequence Modeling ($T=1$ Anti-Pattern)
- In both `preprocess_daisee.py` and `video_only/extract.py`, features were temporally aggregated (mean/std) into a single flat vector per clip/window ($T=1$).
- The model trained on these vectors (`DAiSEE_MLP` in `models/architectures.py`) was an ordinary feed-forward MLP, NOT a temporal sequence model.
- A temporal Transformer cannot learn temporal dynamics (such as blink rates, gaze shifts, or head nods) if temporal variation is pre-collapsed into scalar averages.

### D. Inconsistent Label Taxonomies & Class Compression
- The official DAiSEE dataset annotates 4 engagement classes:
  - `0`: Very Low
  - `1`: Low
  - `2`: High
  - `3`: Very High
- Existing configs (`configs/feature_schema_v1.json`, `configs/model_config.json`) arbitrarily merged classes into 3 categories (`LOW: [0, 1]`, `MEDIUM: [2]`, `HIGH: [3]`), corrupting the official ground truth.

### E. Unnecessary Multimodal Complexity (AMI Corpus)
- The workspace contained extensive preprocessing code, manifests, and scalers for the AMI Meeting Corpus (audio headset tracks, dialogue act annotations, hand gesture tags).
- Under the project specification, audio, speech, and multimodal fusion are explicitly deferred to focus entirely on a scientifically valid video-only pipeline.

---

## 4. File-by-File Inventory

### A. Files That Must Be Removed / Cleaned Up
| File / Directory | Reason for Removal |
|---|---|
| `engagement-ai/data/annotations/ami/` | AMI corpus annotations (audio/speech/gestures); out of scope. |
| `engagement-ai/data/processed/ami/` | Processed AMI multimodal audio/video files. |
| `engagement-ai/splits/ami_manifest.json` | Multimodal AMI split manifest. |
| `engagement-ai/scalers/ami_scaler.json` | AMI multimodal scaler. |
| `engagement-ai/preprocessing/preprocess_ami.py` | AMI preprocessing script. |
| `engagement-ai/preprocessing/correct_ami_pipeline.py` | AMI correction script. |
| `engagement-ai/preprocessing/check_audio_streams.py` | Audio stream check script. |
| `engagement-ai/training/train_ami_auxiliary.py` | AMI multi-task training script. |
| `engagement-ai/reports/ami_annotation_inventory.json` | AMI report. |
| `engagement-ai/reports/ami_preprocessing_validation.json` | AMI validation report. |
| `engagement-ai/scratch/inspect_ami_zips.py` | Temporary AMI inspect script. |
| `engagement-ai/scratch/generate_ami_annotation_inventory.py` | Temporary AMI annotation script. |
| `engagement-ai/scratch/ami_cam_check/` | Scratch camera check images. |
| `YoomX_Engagement_Training.ipynb` (repo root) | Outdated multimodal notebook. |
| `engagement-ai/video_only/` | Redundant prototype directory; logic consolidated into unified pipeline. |

### B. Files That Must Be Modified
| File | Required Modifications |
|---|---|
| `hooks/useVideoFeatures.ts` | Align client-side feature extraction with the centralized 16-feature schema at 8 FPS. Maintain rolling 32-frame buffer. Eliminate `computePixelDiffFallback` score fabrication. |
| `hooks/useEngagement.ts` | Send 32-frame visual sequence buffer with face validity masks. Remove fabricated audio/text fallbacks. Handle 4-class engagement states. |
| `server/src/socket/engagementHandler.ts` | Pass through video sequence batches and validity masks. Handle 4-class levels (`VERY_LOW`, `LOW`, `HIGH`, `VERY_HIGH`). |
| `server/src/services/EngagementService.ts` | Update payload schema and handle `face_unavailable` and `unavailable` statuses explicitly. |
| `components/EngagementPanel.tsx` | Display 4-class engagement levels (`Very Low`, `Low`, `High`, `Very High`), confidence, and honest status states (`LIVE`, `PROCESSING`, `FACE NOT DETECTED`, `MODEL UNAVAILABLE`). |
| `components/VideoTile.tsx` | Show honest badge states without synthetic fallbacks. |
| `engagement-ai/app/main.py` | Expose `/predict/video-engagement` and update `/predict-engagement` for 4-class temporal sequences `[B, 32, F]` with validity masks. |
| `engagement-ai/app/inference.py` | Load Video Temporal Transformer and scaler; compute expected engagement score using formula: $0 \cdot P(\text{Very Low}) + 33.33 \cdot P(\text{Low}) + 66.67 \cdot P(\text{High}) + 100 \cdot P(\text{Very High})$. |
| `engagement-ai/app/schemas.py` | Define strict Pydantic schemas for video temporal sequences `[32, F]` and 4-class outputs. |
| `engagement-ai/models/architectures.py` | Implement `VideoTemporalTransformer` with feature projection, learnable CLS token, Transformer encoder, key padding mask, and 4-class head. |
| `engagement-ai/models/datasets.py` | Implement `DAiSEETemporalDataset` reading `[32, F]` sequences with face validity masks. |

### C. Files That Should Remain Unchanged
| File | Purpose / Reason to Keep Unchanged |
|---|---|
| `providers/WebRTCContext.tsx` | Core mesh WebRTC signaling and media stream lifecycle. Stable and working. |
| `components/MeetingRoom.tsx` (core layout) | Video tile grid and meeting layout logic. |
| `server/src/index.ts` | Server bootstrap and Socket.IO initialization. |
| `speech-service/` | Live captioning and translation service. Independent of video engagement. |

---

## 5. Training vs. Live Schema Compatibility Plan

To guarantee that $\text{training\_features} \equiv \text{live\_features}$, a single centralized schema will be defined at `training/config/video_feature_schema.json` and mirrored in `models/video_feature_schema.json`.

### Feature Schema Definition ($F = 16$):
| Index | Feature Name | Range | Description |
|---|---|---|---|
| 0 | `face_present` | $[0, 1]$ | Face detection indicator (1.0 = present, 0.0 = absent) |
| 1 | `face_confidence` | $[0.0, 1.0]$ | Fraction of facial landmarks within the visible viewport |
| 2 | `left_eye_ear` | $[0.0, 1.0]$ | Eye Aspect Ratio of left eye |
| 3 | `right_eye_ear` | $[0.0, 1.0]$ | Eye Aspect Ratio of right eye |
| 4 | `eye_ear_mean` | $[0.0, 1.0]$ | Mean EAR: $0.5 \cdot (\text{ear}_L + \text{ear}_R)$ |
| 5 | `eye_ear_diff` | $[0.0, 1.0]$ | Absolute difference: $|\text{ear}_L - \text{ear}_R|$ |
| 6 | `gaze_x` | $[-1.0, 1.0]$ | Approximate horizontal iris displacement relative to eye corners |
| 7 | `gaze_y` | $[-1.0, 1.0]$ | Approximate vertical iris displacement relative to eye height |
| 8 | `head_yaw` | $[-90^{\circ}, 90^{\circ}]$ | Head yaw angle in degrees |
| 9 | `head_pitch` | $[-90^{\circ}, 90^{\circ}]$ | Head pitch angle in degrees |
| 10 | `head_roll` | $[-180^{\circ}, 180^{\circ}]$ | Head roll angle in degrees (inter-eye axis) |
| 11 | `facial_motion` | $[0.0, 1.0]$ | Frame-to-frame Euclidean motion of face bounding box center |
| 12 | `landmark_motion` | $[0.0, 1.0]$ | Frame-to-frame mean motion of key facial anchor points |
| 13 | `mouth_openness` | $[0.0, 1.0]$ | Ratio of vertical mouth opening to face width |
| 14 | `face_size` | $[0.0, 1.0]$ | Bounding box area normalized by frame area |
| 15 | `face_center_dist` | $[0.0, 1.0]$ | Normalized Euclidean distance of face center from image center |

### Temporal Structure:
- Target FPS: $8$ FPS.
- Window Duration: $4.0$ seconds ($T = 32$ frames).
- Stride: $2.0$ seconds ($16$ frames).
- Input Tensor: $[B, 32, 16]$.
- Face Validity Mask: $[B, 32]$ where $0$ indicates missing face.

---

## 6. Deployment & Runtime Risks

1. **Client CPU Load (MediaPipe in Browser):**
   - Running MediaPipe FaceMesh at 8 FPS on low-end hardware can drop frames.
   - *Mitigation:* The rolling buffer is timestamp-aware and samples at 125ms intervals. If a frame is dropped, the validity mask reflects missing data rather than fabricating synthetic points.

2. **Data Leakage Across Splits:**
   - DAiSEE participant IDs must be strictly partitioned. Overlapping sliding windows from the same subject must never cross train and validation/test splits.
   - *Mitigation:* Partitions are created strictly by participant ID prefixes (first 6 digits of ClipID).

3. **Missing-Face Edge Cases:**
   - Users turning off cameras, looking away completely, or experiencing occlusion.
   - *Mitigation:* Explicit `face_unavailable` status state returned by inference engine and rendered cleanly in UI without fallback percentages.
