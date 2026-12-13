/**
 * hooks/useVideoFeatures.ts
 * Real-time client-side video feature extraction using MediaPipe FaceMesh.
 *
 * CRITICAL EQUIVALENCE GUARANTEE:
 * Reproduces the EXACT mathematical formulas used by preprocessing/extract_daisee_sequences.py
 * across all 16 canonical visual features at 8 FPS (125ms intervals).
 *
 * NO-FAKE RULE:
 * Absolutely NO brightness heuristics, pixel-diff fallbacks, or synthetic confidence scores.
 * When face is absent: feature vector is strictly zeros(16) and mask is 0.
 */

import { useEffect, useRef, useState, useCallback } from 'react';
import { VideoFeatures } from '@/types/engagement';

interface UseVideoFeaturesOptions {
  stream: MediaStream | null;
  isCamOff: boolean;
  enabled?: boolean;
  participantId?: string;
}

// 16 Canonical Features in Exact Index Order (0 to 15)
export const CANONICAL_ZERO_FEATURES: VideoFeatures = {
  headYaw: 0.0,
  headPitch: 0.0,
  headRoll: 0.0,
  eyeAspectRatioLeft: 0.0,
  eyeAspectRatioRight: 0.0,
  mouthAspectRatio: 0.0,
  approxGazeX: 0.0,
  approxGazeY: 0.0,
  eyebrowRaiseLeft: 0.0,
  eyebrowRaiseRight: 0.0,
  faceCentroidX: 0.0,
  faceCentroidY: 0.0,
  faceBboxArea: 0.0,
  landmarkMotion: 0.0,
  faceQuality: 0.0,
  facePresent: 0.0,
  // Legacy aliases
  faceConfidence: 0.0,
  gazeX: 0.0,
  gazeY: 0.0,
  eyeOpenness: 0.0,
  faceVisibility: 0.0,
  activity: 0.0,
};

// Stable landmark subset for motion tracking (matching extract_daisee_sequences.py)
const MOTION_LANDMARKS = [1, 33, 61, 133, 152, 263, 291, 362, 13, 14, 159, 145, 386, 374];

// MediaPipe loader defensive guard
function installMediaPipeGuard() {
  if (typeof window === 'undefined') return;
  const w = window as any;
  if (!w.createMediapipeSolutionsPackedAssets) {
    w.createMediapipeSolutionsPackedAssets = {};
  }
  const root = w.createMediapipeSolutionsPackedAssets;
  if (!root.dataFileDownloads || typeof root.dataFileDownloads !== 'object') {
    root.dataFileDownloads = new Proxy(root.dataFileDownloads || {}, {
      get(target: any, prop: string | symbol) {
        if (!(prop in target)) {
          target[prop] = { loaded: 0, total: 1 };
        }
        return target[prop];
      },
    });
  }
}

// Module-level singleton FaceMesh instance
let sharedFaceMeshInstance: any = null;
let sharedFaceMeshPromise: Promise<any> | null = null;
let activeResultsCallback: ((results: any) => void) | null = null;

async function getOrInitFaceMesh(): Promise<any> {
  if (sharedFaceMeshInstance) return sharedFaceMeshInstance;
  if (sharedFaceMeshPromise) return sharedFaceMeshPromise;

  installMediaPipeGuard();

  sharedFaceMeshPromise = (async () => {
    try {
      const mpFaceMesh = await import('@mediapipe/face_mesh');
      const FaceMeshConstructor =
        mpFaceMesh.FaceMesh ||
        (mpFaceMesh as any).default?.FaceMesh ||
        (mpFaceMesh as any).default;

      if (!FaceMeshConstructor) {
        console.warn('[useVideoFeatures] MediaPipe FaceMesh constructor not found');
        return null;
      }

      const faceMesh = new FaceMeshConstructor({
        locateFile: (file: string) =>
          `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/${file}`,
      });

      faceMesh.setOptions({
        maxNumFaces: 1,
        refineLandmarks: true, // required for iris landmarks 468-477
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      faceMesh.onResults((results: any) => {
        if (activeResultsCallback) {
          activeResultsCallback(results);
        }
      });

      sharedFaceMeshInstance = faceMesh;
      console.log('[useVideoFeatures] MediaPipe FaceMesh initialized successfully');
      return faceMesh;
    } catch (err) {
      console.warn('[useVideoFeatures] MediaPipe FaceMesh init failed:', err);
      return null;
    }
  })();

  return sharedFaceMeshPromise;
}

export function useVideoFeatures({
  stream,
  isCamOff,
  enabled = true,
  participantId,
}: UseVideoFeaturesOptions): {
  videoFeatures: VideoFeatures;
  videoMask: number;
  getVideoFeatures: () => VideoFeatures;
  getVideoSequence: () => {
    features: number[][];
    mask: number[];
    bufferReady: boolean;
    bufferCount: number;
  };
} {
  const featuresRef = useRef<VideoFeatures>(CANONICAL_ZERO_FEATURES);
  const [videoMask, setVideoMask] = useState<number>(0);

  // Authoritative Chronological 32-Frame FIFO Buffer (T=32 frames, F=16 features)
  const sequenceBufferRef = useRef<Array<{ features: number[]; mask: number; timestamp: number }>>([]);
  const prevMotionVecRef = useRef<number[] | null>(null);

  const hiddenVideoRef = useRef<HTMLVideoElement | null>(null);
  const hiddenCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!enabled || isCamOff || !stream) {
      setVideoMask(0);
      featuresRef.current = CANONICAL_ZERO_FEATURES;
      sequenceBufferRef.current = [];
      prevMotionVecRef.current = null;
      return;
    }

    const videoTrack = stream.getVideoTracks()[0];
    if (!videoTrack || !videoTrack.enabled || videoTrack.readyState !== 'live') {
      setVideoMask(0);
      featuresRef.current = CANONICAL_ZERO_FEATURES;
      sequenceBufferRef.current = [];
      prevMotionVecRef.current = null;
      return;
    }

    const isSynthetic = (videoTrack as any).isSynthetic || (stream as any).isSynthetic;
    if (isSynthetic) {
      // Synthetic canvas video (camera locked or placeholder) — no real human face.
      // Strict NO-FAKE RULE: zero vector and mask=0, skip heavy WASM FaceMesh computation
      setVideoMask(0);
      featuresRef.current = CANONICAL_ZERO_FEATURES;
      sequenceBufferRef.current = [];
      prevMotionVecRef.current = null;
      return;
    }

    setVideoMask(1);

    let isDestroyed = false;
    let isProcessing = false;

    const video = document.createElement('video');
    video.autoplay = true;
    video.muted = true;
    video.playsInline = true;
    video.srcObject = new MediaStream([videoTrack]);
    hiddenVideoRef.current = video;

    const canvas = document.createElement('canvas');
    canvas.width = 320;
    canvas.height = 240;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    hiddenCanvasRef.current = canvas;

    video.play().catch(() => {});

    activeResultsCallback = (results: any) => {
      if (isDestroyed) return;
      processFaceMeshResults(results);
    };

    getOrInitFaceMesh().catch(() => {});

    /**
     * Exact mathematical implementation of the 16 canonical visual features
     * matching preprocessing/extract_daisee_sequences.py
     */
    function processFaceMeshResults(results: any) {
      const landmarks = results?.multiFaceLandmarks?.[0];
      const now = Date.now();

      if (!landmarks || landmarks.length === 0) {
        // Missing face: NO-FAKE RULE -> strictly zero vector and mask=0
        featuresRef.current = CANONICAL_ZERO_FEATURES;
        pushToBuffer(new Array(16).fill(0.0), 0, now);
        return;
      }

      const lm = landmarks;
      const n = lm.length;

      // --- Bounding Box (matching extract_daisee_sequences.py lines 288-295) ---
      let minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
      let inFrameCount = 0;
      for (let i = 0; i < n; i++) {
        const p = lm[i];
        if (p.x >= 0.0 && p.x <= 1.0 && p.y >= 0.0 && p.y <= 1.0) inFrameCount++;
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      const bw = Math.max(maxX - minX, 1e-6);
      const bh = Math.max(maxY - minY, 1e-6);

      // --- [0-2] Head Pose (Trigonometric projection with [-90, 90] branch-flip correction) ---
      // Roll: angle of eye corner vector (lm[33] to lm[263])
      let headRoll = Math.atan2(lm[263].y - lm[33].y, lm[263].x - lm[33].x) * (180.0 / Math.PI);
      if (headRoll > 90.0) headRoll -= 180.0;
      else if (headRoll < -90.0) headRoll += 180.0;

      // Yaw: horizontal displacement of nose tip (1) from eye midpoint
      const midEyeX = 0.5 * (lm[33].x + lm[263].x);
      const eyeDist = Math.hypot(lm[263].x - lm[33].x, lm[263].y - lm[33].y) + 1e-6;
      const noseOffsetX = (lm[1].x - midEyeX) / eyeDist;
      let headYaw = noseOffsetX * 90.0;
      if (headYaw > 90.0) headYaw -= 180.0;
      else if (headYaw < -90.0) headYaw += 180.0;

      // Pitch: vertical position of nose tip between eye midpoint and chin (152)
      const midEyeY = 0.5 * (lm[33].y + lm[263].y);
      const faceHeight = Math.abs(lm[152].y - midEyeY) + 1e-6;
      const noseRatioY = (lm[1].y - midEyeY) / faceHeight;
      const headPitch = Math.max(-90.0, Math.min(90.0, (noseRatioY - 0.42) * 110.0));

      // --- [3-4] Eye Aspect Ratio (EAR) (extract_daisee_sequences.py lines 232-237, 299-301) ---
      // Left eye: outer 33, inner 133, upper 159, lower 145
      const horizL = Math.abs(lm[33].x - lm[133].x) + 1e-6;
      const vertL = Math.abs(lm[159].y - lm[145].y);
      const earL = Math.max(0.0, Math.min(1.0, vertL / horizL));

      // Right eye: outer 263, inner 362, upper 386, lower 374
      const horizR = Math.abs(lm[263].x - lm[362].x) + 1e-6;
      const vertR = Math.abs(lm[386].y - lm[374].y);
      const earR = Math.max(0.0, Math.min(1.0, vertR / horizR));

      // --- [5] Mouth Aspect Ratio (extract_daisee_sequences.py line 304) ---
      // formula: clip(abs(lm[13].y - lm[14].y) / (bw + 1e-6) * 8.0, 0.0, 1.0)
      const mouthVert = Math.abs(lm[13].y - lm[14].y);
      const mouthAR = Math.max(0.0, Math.min(1.0, (mouthVert / bw) * 8.0));

      // --- [6-7] Approx Gaze from Iris (extract_daisee_sequences.py lines 240-259) ---
      let approxGazeX = 0.0;
      let approxGazeY = 0.0;
      if (n >= 478) {
        const getEyeGaze = (outerIdx: number, innerIdx: number, irisIds: number[]) => {
          const outer = lm[outerIdx];
          const inner = lm[innerIdx];
          let sx = 0.0, sy = 0.0;
          for (const id of irisIds) { sx += lm[id].x; sy += lm[id].y; }
          const irisX = sx / irisIds.length;
          const irisY = sy / irisIds.length;
          const midX = 0.5 * (outer.x + inner.x);
          const midY = 0.5 * (outer.y + inner.y);
          const width = Math.hypot(inner.x - outer.x, inner.y - outer.y) + 1e-6;
          const height = Math.abs(outer.y - inner.y) + width * 0.35;
          return {
            gx: (irisX - midX) / width,
            gy: (irisY - midY) / (height + 1e-6),
          };
        };

        const leftGaze = getEyeGaze(33, 133, [468, 469, 470, 471, 472]);
        const rightGaze = getEyeGaze(263, 362, [473, 474, 475, 476, 477]);
        approxGazeX = Math.max(-1.0, Math.min(1.0, 0.5 * (leftGaze.gx + rightGaze.gx)));
        approxGazeY = Math.max(-1.0, Math.min(1.0, 0.5 * (leftGaze.gy + rightGaze.gy)));
      }

      // --- [8-9] Eyebrow Raise (extract_daisee_sequences.py lines 310-313) ---
      // formula: abs(lm[brow].y - lm[eye_upper].y) / inter_eye
      const interEye = Math.hypot(lm[33].x - lm[263].x, lm[33].y - lm[263].y) + 1e-6;
      const eyebrowRaiseLeft = Math.abs(lm[70].y - lm[159].y) / interEye;
      const eyebrowRaiseRight = Math.abs(lm[300].y - lm[386].y) / interEye;

      // --- [10-12] Face Centroid & Area (extract_daisee_sequences.py lines 316-318) ---
      const faceCentroidX = 0.5 * (minX + maxX);
      const faceCentroidY = 0.5 * (minY + maxY);
      const faceBboxArea = Math.max(0.0, Math.min(1.0, bw * bh));

      // --- [13] Landmark Motion (extract_daisee_sequences.py lines 320-330) ---
      // L2 norm across 14 semantic landmarks between frames
      const curMotionVec: number[] = [];
      for (const idx of MOTION_LANDMARKS) {
        curMotionVec.push(lm[idx].x, lm[idx].y, lm[idx].z || 0.0);
      }

      let landmarkMotion = 0.0;
      if (prevMotionVecRef.current && prevMotionVecRef.current.length === curMotionVec.length) {
        let sumSq = 0.0;
        for (let i = 0; i < curMotionVec.length; i++) {
          const d = curMotionVec[i] - prevMotionVecRef.current[i];
          sumSq += d * d;
        }
        landmarkMotion = Math.sqrt(sumSq);
      }
      prevMotionVecRef.current = curMotionVec;

      // --- [14] Face Quality (extract_daisee_sequences.py line 335) ---
      const faceQuality = Math.max(0.0, Math.min(1.0, inFrameCount / n));

      // --- [15] Face Present ---
      const facePresent = 1.0;

      // Assemble 16-element array in strict canonical index order
      const rawVector = [
        parseFloat(headYaw.toFixed(4)),            // 0: head_yaw
        parseFloat(headPitch.toFixed(4)),          // 1: head_pitch
        parseFloat(headRoll.toFixed(4)),           // 2: head_roll
        parseFloat(earL.toFixed(4)),               // 3: eye_aspect_ratio_left
        parseFloat(earR.toFixed(4)),               // 4: eye_aspect_ratio_right
        parseFloat(mouthAR.toFixed(4)),            // 5: mouth_aspect_ratio
        parseFloat(approxGazeX.toFixed(4)),        // 6: approx_gaze_x
        parseFloat(approxGazeY.toFixed(4)),        // 7: approx_gaze_y
        parseFloat(eyebrowRaiseLeft.toFixed(4)),   // 8: eyebrow_raise_left
        parseFloat(eyebrowRaiseRight.toFixed(4)),  // 9: eyebrow_raise_right
        parseFloat(faceCentroidX.toFixed(4)),      // 10: face_centroid_x
        parseFloat(faceCentroidY.toFixed(4)),      // 11: face_centroid_y
        parseFloat(faceBboxArea.toFixed(4)),       // 12: face_bbox_area
        parseFloat(landmarkMotion.toFixed(4)),     // 13: landmark_motion
        parseFloat(faceQuality.toFixed(4)),        // 14: face_quality
        facePresent,                               // 15: face_present
      ];

      const frameFeatures: VideoFeatures = {
        headYaw: rawVector[0],
        headPitch: rawVector[1],
        headRoll: rawVector[2],
        eyeAspectRatioLeft: rawVector[3],
        eyeAspectRatioRight: rawVector[4],
        mouthAspectRatio: rawVector[5],
        approxGazeX: rawVector[6],
        approxGazeY: rawVector[7],
        eyebrowRaiseLeft: rawVector[8],
        eyebrowRaiseRight: rawVector[9],
        faceCentroidX: rawVector[10],
        faceCentroidY: rawVector[11],
        faceBboxArea: rawVector[12],
        landmarkMotion: rawVector[13],
        faceQuality: rawVector[14],
        facePresent: rawVector[15],
        // Legacy getters
        faceConfidence: rawVector[14],
        gazeX: (rawVector[6] + 1.0) * 0.5,
        gazeY: (rawVector[7] + 1.0) * 0.5,
        eyeOpenness: (rawVector[3] + rawVector[4]) * 0.5,
        faceVisibility: 1.0,
        activity: Math.min(1.0, rawVector[13] * 10.0),
      };

      featuresRef.current = frameFeatures;
      pushToBuffer(rawVector, 1, now);
    }

    function pushToBuffer(features: number[], mask: number, timestamp: number) {
      const buf = sequenceBufferRef.current;
      buf.push({ features, mask, timestamp });
      // Keep maximum 32 frames in FIFO
      if (buf.length > 32) {
        buf.shift();
      }
    }

    // Process frames at 8 FPS (every 125ms)
    const interval = setInterval(async () => {
      // Pause FaceMesh when tab is in background to prevent CPU thrashing in multi-tab testing
      if (typeof document !== 'undefined' && document.hidden) return;
      if (isDestroyed || isProcessing || !ctx || video.readyState < 2 || video.videoWidth === 0) return;

      isProcessing = true;
      try {
        ctx.drawImage(video, 0, 0, 320, 240);
        if (sharedFaceMeshInstance) {
          try {
            await sharedFaceMeshInstance.send({ image: canvas });
          } catch (meshErr) {
            console.warn('[useVideoFeatures] FaceMesh send error:', meshErr);
          }
        }
      } catch (err) {
        console.warn('[useVideoFeatures] Frame capture error:', err);
      } finally {
        isProcessing = false;
      }
    }, 125);

    return () => {
      isDestroyed = true;
      clearInterval(interval);
      if (activeResultsCallback) {
        activeResultsCallback = null;
      }
      if (hiddenVideoRef.current) {
        hiddenVideoRef.current.srcObject = null;
        hiddenVideoRef.current = null;
      }
      hiddenCanvasRef.current = null;
      sequenceBufferRef.current = [];
      prevMotionVecRef.current = null;
    };
  }, [stream, isCamOff, enabled]);

  const getVideoFeatures = useCallback((): VideoFeatures => {
    return featuresRef.current;
  }, []);

  /**
   * Returns chronological [32, 16] sequence and [32] mask.
   * If buffer has < 32 frames, pads on the left with zeros and mask=0.
   */
  const getVideoSequence = useCallback((): {
    features: number[][];
    mask: number[];
    bufferReady: boolean;
    bufferCount: number;
  } => {
    const buf = sequenceBufferRef.current;
    const count = buf.length;
    const bufferReady = count >= 32;

    const feats: number[][] = [];
    const masks: number[] = [];

    // Left-pad with zeros if fewer than 32 frames
    if (count < 32) {
      const padLen = 32 - count;
      for (let i = 0; i < padLen; i++) {
        feats.push(new Array(16).fill(0.0));
        masks.push(0);
      }
    }

    for (const item of buf) {
      feats.push(item.features);
      masks.push(item.mask);
    }

    return {
      features: feats,
      mask: masks,
      bufferReady,
      bufferCount: count,
    };
  }, []);

  return {
    videoFeatures: featuresRef.current,
    videoMask,
    getVideoFeatures,
    getVideoSequence,
  };
}
