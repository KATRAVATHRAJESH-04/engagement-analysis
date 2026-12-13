import os
import sys
from pathlib import Path
import asyncio

# Setup paths to import from app
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from app.inference import InferenceEngine
from app.preprocessing import FeatureNormalizer, preprocess_participant
from app.schemas import ParticipantFeatures, VideoFeatures
from video_only.extract import extract_clip_windows
from video_only.daisee import DaiseeClip
from video_only.cv_pipeline import FaceMeshExtractor
import json

def test_offline_inference():
    print("Testing DAiSEE offline inference...")
    
    # 1. Initialize Inference Engine
    model_path = os.path.join("models", "engagement_transformer_v1.onnx")
    config_path = os.path.join("configs", "model_config.json")
    
    engine = InferenceEngine(model_path, config_path)
    if not engine.model_loaded:
        print("FAIL: Model failed to load.")
        return
        
    print(f"MODEL LOAD = PASS (Backend: {engine.backend})")
    
    # 2. Extract features from a real DAiSEE clip
    clip_path = r"C:\Users\ASUS\Downloads\DAiSEE\DAiSEE\DataSet\Train\110001\1100011064\1100011064.avi"
    # Actually just look in Labels for the label. But for now we just verify features are extracted.
    
    clip = DaiseeClip(
        participant_id="110001",
        video_id="1100011064",
        video_path=clip_path,
        engagement_label=3 # Assume highly engaged from previous traces
    )
    
    extractor = FaceMeshExtractor()
    print("Extracting features using FaceMesh (this may take a moment)...")
    try:
        windows = extract_clip_windows(clip, extractor, window_sec=4.0, stride_sec=2.0)
    finally:
        extractor.close()
        
    if not windows:
        print("FAIL: No features extracted from DAiSEE clip.")
        return
        
    print(f"REAL_FEATURE_EXTRACTION = PASS (Extracted {len(windows)} windows)")
    
    # Take first window
    w = windows[0]
    
    # Create the VideoFeatures pydantic model exactly as in FastAPI
    video_features = VideoFeatures(
        facePresent=w["face_presence"],
        faceConfidence=w["face_confidence"],
        headYaw=w["head_yaw"],
        headPitch=w["head_pitch"],
        headRoll=w["head_roll"],
        gazeX=w["approx_gaze_x"],
        gazeY=w["approx_gaze_y"],
        eyeOpenness=w["eye_openness"],
        faceVisibility=1.0 - w["missing_face_fraction"],
        activity=w["face_movement"] # Using face_movement as activity
    )
    
    participant = ParticipantFeatures(
        participantId="110001",
        timestamp=int(w["window_start_s"] * 1000),
        video=video_features,
        videoMask=1
    )
    
    normalizer = FeatureNormalizer("configs/normalization_v1.json")
    
    # 3. Preprocess
    video_feat, audio_feat, text_feat, inter_feat, masks = preprocess_participant(participant, normalizer)
    
    # Expand to batch (1, 1, dims)
    import numpy as np
    v_b = np.expand_dims(video_feat, axis=(0, 1))
    a_b = np.expand_dims(audio_feat, axis=(0, 1))
    t_b = np.expand_dims(text_feat, axis=(0, 1))
    i_b = np.expand_dims(inter_feat, axis=(0, 1))
    m_b = np.expand_dims(masks, axis=(0, 1))
    
    print(f"Feature shape: {v_b.shape}")
    
    # 4. Predict
    predictions = engine.predict_batch(v_b, a_b, t_b, i_b, m_b)
    
    if predictions:
        print(f"OFFLINE_INFERENCE = PASS")
        print(f"Prediction: {predictions[0]}")
    else:
        print("FAIL: No prediction returned.")

if __name__ == "__main__":
    test_offline_inference()
