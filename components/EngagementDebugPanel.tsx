/**
 * components/EngagementDebugPanel.tsx
 * Developer inspector panel displaying raw 16-feature canonical vectors,
 * 4-class probabilities, temporal buffer readiness, and inference status.
 */

'use client';

import React, { useState } from 'react';
import { ParticipantEngagementFeatures, ParticipantPrediction } from '@/types/engagement';
import { ChevronDown, ChevronRight, Terminal } from 'lucide-react';

interface EngagementDebugPanelProps {
  currentFeatures: ParticipantEngagementFeatures | null;
  myPrediction: ParticipantPrediction | null;
  modelLoaded: boolean;
  modelVersion: string;
}

export const EngagementDebugPanel: React.FC<EngagementDebugPanelProps> = ({
  currentFeatures,
  myPrediction,
  modelLoaded,
  modelVersion,
}) => {
  const [isExpanded, setIsExpanded] = useState(false);

  const video = currentFeatures?.video;
  const seqLength = currentFeatures?.videoSequence?.length || 0;
  const probs = myPrediction?.classProbabilities;

  return (
    <div className="rounded-xl border border-white/10 bg-dark-3/80 overflow-hidden text-xs text-slate-300">
      <button
        type="button"
        onClick={() => setIsExpanded((prev) => !prev)}
        className="w-full flex items-center justify-between p-3 bg-dark-2/50 hover:bg-dark-2 transition text-left"
      >
        <div className="flex items-center gap-2 font-mono text-[11px] text-sky-400">
          <Terminal size={14} />
          <span>Canonical Video AI Inspector</span>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-medium ${
              modelLoaded ? 'bg-emerald-500/20 text-emerald-400' : 'bg-amber-500/20 text-amber-400'
            }`}
          >
            {modelLoaded ? 'MODEL_ACTIVE' : 'NO_MODEL'}
          </span>
          {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </div>
      </button>

      {isExpanded && (
        <div className="p-3 space-y-3 font-mono text-[11px] bg-black/40 border-t border-white/5 max-h-96 overflow-y-auto custom-scrollbar">
          {/* Engine & Pipeline State */}
          <div className="space-y-1 py-1 border-b border-white/5">
            <div className="flex justify-between">
              <span className="text-slate-400">Model Version:</span>
              <span className="text-white">{modelVersion || '1.0'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Schema Version:</span>
              <span className="text-white">2.0 (F=16, T=32, FPS=8)</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Inference Status:</span>
              <span className="text-amber-300 font-semibold">{myPrediction?.status || 'Waiting'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Buffer Readiness:</span>
              <span className="text-white">{seqLength}/32 frames ({seqLength >= 32 ? 'READY' : 'BUFFERING'})</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Predicted Class:</span>
              <span className="text-emerald-400 font-semibold">{myPrediction?.engagementLevel || 'N/A'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Confidence:</span>
              <span className="text-white">
                {myPrediction?.confidence !== null && myPrediction?.confidence !== undefined
                  ? `${(myPrediction.confidence * 100).toFixed(1)}%`
                  : 'N/A'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Expected Score:</span>
              <span className="text-cyan-400 font-semibold">
                {myPrediction?.engagementScore !== null && myPrediction?.engagementScore !== undefined
                  ? `${myPrediction.engagementScore}%`
                  : 'N/A'}
              </span>
            </div>
          </div>

          {/* 4-Class Probabilities */}
          {probs && (
            <div className="py-1 border-b border-white/5">
              <div className="text-[10px] font-semibold text-slate-400 uppercase tracking-wider mb-1.5">
                4-Class Softmax Probabilities
              </div>
              <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                <div className="flex justify-between bg-white/5 px-2 py-1 rounded">
                  <span className="text-rose-400">Very Low:</span>
                  <span>{((probs['Very Low'] || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between bg-white/5 px-2 py-1 rounded">
                  <span className="text-amber-400">Low:</span>
                  <span>{((probs['Low'] || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between bg-white/5 px-2 py-1 rounded">
                  <span className="text-cyan-400">High:</span>
                  <span>{((probs['High'] || 0) * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between bg-white/5 px-2 py-1 rounded">
                  <span className="text-emerald-400">Very High:</span>
                  <span>{((probs['Very High'] || 0) * 100).toFixed(2)}%</span>
                </div>
              </div>
            </div>
          )}

          {/* Canonical 16 Visual Features */}
          {video ? (
            <div className="space-y-1.5 pt-1">
              <div className="flex justify-between items-center text-[10px] font-semibold text-indigo-300 uppercase tracking-wider">
                <span>📹 Canonical 16 Features (Raw)</span>
                <span>Mask: {currentFeatures.videoMask}</span>
              </div>
              <div className="grid grid-cols-2 gap-1 text-[10px] bg-white/5 p-2 rounded text-slate-300">
                <div>[0] Yaw: {video.headYaw?.toFixed(1)}°</div>
                <div>[1] Pitch: {video.headPitch?.toFixed(1)}°</div>
                <div>[2] Roll: {video.headRoll?.toFixed(1)}°</div>
                <div>[3] EAR (L): {video.eyeAspectRatioLeft?.toFixed(3)}</div>
                <div>[4] EAR (R): {video.eyeAspectRatioRight?.toFixed(3)}</div>
                <div>[5] Mouth AR: {video.mouthAspectRatio?.toFixed(3)}</div>
                <div>[6] Gaze X: {video.approxGazeX?.toFixed(3)}</div>
                <div>[7] Gaze Y: {video.approxGazeY?.toFixed(3)}</div>
                <div>[8] Brow (L): {video.eyebrowRaiseLeft?.toFixed(3)}</div>
                <div>[9] Brow (R): {video.eyebrowRaiseRight?.toFixed(3)}</div>
                <div>[10] Centroid X: {video.faceCentroidX?.toFixed(3)}</div>
                <div>[11] Centroid Y: {video.faceCentroidY?.toFixed(3)}</div>
                <div>[12] BBox Area: {video.faceBboxArea?.toFixed(3)}</div>
                <div>[13] Motion: {video.landmarkMotion?.toFixed(4)}</div>
                <div>[14] Quality: {video.faceQuality?.toFixed(3)}</div>
                <div>[15] Present: {video.facePresent}</div>
              </div>
            </div>
          ) : (
            <div className="text-slate-500 py-2 text-center">No video features active</div>
          )}
        </div>
      )}
    </div>
  );
};

export default EngagementDebugPanel;
