/**
 * components/EngagementPanel.tsx
 * Real-Time Video-Only Engagement Analysis Panel.
 *
 * Features:
 * - Circular SVG gauge with dynamic glow for room engagement score
 * - Color-coded 4-class DAiSEE ordinal status levels (Very High, High, Low, Very Low)
 * - Honest null states: "No Active Face" and "Buffering (N/32)" with NO synthetic scores
 * - Real-time sparkline timeline (EngagementTimeline)
 * - Per-participant 4-class engagement predictions and confidence breakdown
 * - Integrated developer debug inspector (EngagementDebugPanel)
 */

'use client';

import React from 'react';
import {
  X,
  Sparkles,
  ShieldCheck,
  Activity,
  AlertTriangle,
  Eye,
  BarChart2,
  ToggleLeft,
  ToggleRight,
} from 'lucide-react';
import { EngagementState } from '@/hooks/useEngagement';
import { EngagementTimeline } from './EngagementTimeline';
import { EngagementDebugPanel } from './EngagementDebugPanel';
import { EngagementLevel } from '@/types/engagement';

interface EngagementPanelProps {
  engagement: EngagementState;
  onClose: () => void;
  participantNames?: Record<string, string>;
  myUserId: string;
}

export const EngagementPanel: React.FC<EngagementPanelProps> = ({
  engagement,
  onClose,
  participantNames = {},
  myUserId,
}) => {
  const {
    meetingScore,
    meetingLevel,
    participants,
    myPrediction,
    modelLoaded,
    modelVersion,
    isEngagementEnabled,
    toggleEngagement,
    history,
    currentFeatures,
  } = engagement;

  // Level color palette for official 4-class DAiSEE ordinal scale
  const getLevelBadge = (level: EngagementLevel | null | undefined) => {
    switch (level) {
      case 'Very High':
        return 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30';
      case 'High':
        return 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30';
      case 'Low':
        return 'bg-amber-500/15 text-amber-400 border border-amber-500/30';
      case 'Very Low':
        return 'bg-rose-500/15 text-rose-400 border border-rose-500/30';
      default:
        return 'bg-slate-500/15 text-slate-400 border border-slate-500/30';
    }
  };

  const getGaugeColor = (level: EngagementLevel | null | undefined) => {
    switch (level) {
      case 'Very High':
        return '#10b981';
      case 'High':
        return '#06b6d4';
      case 'Low':
        return '#f59e0b';
      case 'Very Low':
        return '#f43f5e';
      default:
        return '#64748b';
    }
  };

  const gaugeColor = getGaugeColor(meetingLevel);

  // Circular gauge calculations (r = 40, circumference = 251.32)
  const radius = 40;
  const circumference = 2 * Math.PI * radius;
  const hasValidMeetingScore = meetingScore !== null && !isNaN(meetingScore);
  const strokeDashoffset = hasValidMeetingScore
    ? circumference - (circumference * Math.min(100, Math.max(0, meetingScore!))) / 100
    : circumference;

  const participantEntries = Object.entries(participants);

  return (
    <div className="fixed top-0 bottom-20 right-0 z-40 flex w-full max-w-[400px] flex-col bg-dark-1/95 backdrop-blur-xl border-l border-white/10 shadow-2xl transition-all duration-300">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/10 px-5 py-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-1 text-white shadow-lg shadow-blue-500/20">
            <Activity size={18} className="animate-pulse text-cyan-300" />
          </div>
          <div>
            <h2 className="text-sm font-semibold tracking-tight text-white flex items-center gap-2">
              Engagement Analysis
              <span className="inline-block rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-400">
                Live
              </span>
            </h2>
            <p className="text-[11px] text-slate-400">Video Temporal Transformer (DAiSEE 4-Class)</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={toggleEngagement}
            title={isEngagementEnabled ? 'Disable engagement analysis' : 'Enable engagement analysis'}
            className="text-slate-400 hover:text-white transition p-1"
          >
            {isEngagementEnabled ? (
              <ToggleRight size={22} className="text-emerald-400" />
            ) : (
              <ToggleLeft size={22} className="text-slate-500" />
            )}
          </button>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white transition"
          >
            <X size={18} />
          </button>
        </div>
      </div>

      {/* Body Content */}
      <div className="flex-1 overflow-y-auto p-5 space-y-5 custom-scrollbar">
        {/* MODEL OFFLINE Warning State */}
        {!modelLoaded && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
            <div className="flex items-start gap-3">
              <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <h4 className="text-xs font-semibold text-amber-300">Model Service Offline</h4>
                <p className="text-[11px] leading-relaxed text-amber-200/80">
                  FastAPI service at port 8002 is not responding. Start the service using:
                  <code className="block mt-1 rounded bg-black/40 px-2 py-1 font-mono text-[10px] text-amber-300">
                    uvicorn app.main:app --port 8002
                  </code>
                </p>
                <div className="pt-1 text-[10px] text-amber-300/60 font-mono">
                  Adhering to No-Fake Rule: zero synthetic scores are fabricated.
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Meeting Overall Score Gauge Card */}
        <div className="rounded-2xl border border-white/10 bg-gradient-to-b from-dark-3/80 to-dark-2/60 p-4 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between">
            <div className="space-y-1">
              <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
                Meeting Overall
              </span>
              <div className="flex items-baseline gap-2">
                <span className="text-2xl font-black tracking-tight text-white">
                  {hasValidMeetingScore ? meetingScore : 'No Active Face'}
                </span>
                {hasValidMeetingScore && <span className="text-sm font-semibold text-slate-400">/ 100</span>}
              </div>
              <div className="pt-1">
                <span
                  className={`inline-block rounded-md px-2.5 py-0.5 text-[11px] font-bold uppercase tracking-wider ${getLevelBadge(
                    meetingLevel,
                  )}`}
                >
                  {hasValidMeetingScore ? `${meetingLevel} Engagement` : 'Analyzing...'}
                </span>
              </div>
            </div>

            {/* Circular Gauge */}
            <div className="relative flex items-center justify-center">
              <svg className="h-24 w-24 -rotate-90 transform">
                {/* Background track */}
                <circle
                  cx="48"
                  cy="48"
                  r={radius}
                  stroke="rgba(255, 255, 255, 0.08)"
                  strokeWidth="8"
                  fill="transparent"
                />
                {/* Progress track */}
                <circle
                  cx="48"
                  cy="48"
                  r={radius}
                  stroke={gaugeColor}
                  strokeWidth="8"
                  strokeDasharray={circumference}
                  strokeDashoffset={strokeDashoffset}
                  strokeLinecap="round"
                  fill="transparent"
                  className="transition-all duration-700 ease-out"
                />
              </svg>
              <div className="absolute flex flex-col items-center justify-center text-center">
                <Sparkles size={16} style={{ color: gaugeColor }} className="animate-spin-slow" />
                <span className="text-[10px] font-bold text-slate-400 mt-0.5">
                  {hasValidMeetingScore ? `${meetingScore}%` : '--'}
                </span>
              </div>
            </div>
          </div>

          {/* Sparkline Timeline */}
          <div className="mt-4 pt-3 border-t border-white/5">
            <EngagementTimeline history={history} currentLevel={meetingLevel} />
          </div>
        </div>

        {/* Per-Participant Breakdown */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Participants ({participantEntries.length})
            </h3>
            <span className="text-[11px] text-slate-500">2.5s window updates</span>
          </div>

          {participantEntries.length === 0 ? (
            <div className="rounded-xl border border-white/5 bg-dark-3/40 p-6 text-center text-xs text-slate-400">
              Waiting for participant video streams...
            </div>
          ) : (
            <div className="space-y-2.5">
              {participantEntries.map(([participantId, pred]) => {
                const displayName =
                  participantId === myUserId
                    ? 'You'
                    : participantNames[participantId] || `Participant ${participantId.slice(0, 5)}`;
                const isMe = participantId === myUserId;
                const isLive = pred.status === 'LIVE' || pred.status === 'low_confidence';
                const hasScore = pred.engagementScore !== null && !isNaN(pred.engagementScore);

                return (
                  <div
                    key={participantId}
                    className={`rounded-xl border p-3 transition ${
                      isMe
                        ? 'border-blue-500/30 bg-blue-500/5'
                        : 'border-white/5 bg-dark-3/50 hover:bg-dark-3'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <div className="h-6 w-6 rounded-full bg-slate-700 flex items-center justify-center text-[10px] font-bold text-white">
                          {displayName[0].toUpperCase()}
                        </div>
                        <span className="text-xs font-semibold text-white truncate max-w-[130px]">
                          {displayName}
                        </span>
                        {isMe && (
                          <span className="rounded bg-blue-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-blue-400">
                            You
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5">
                        {isLive && hasScore ? (
                          <>
                            <span className="text-sm font-bold text-white">
                              {pred.engagementScore}%
                            </span>
                            <span
                              className={`rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${getLevelBadge(
                                pred.engagementLevel,
                              )}`}
                            >
                              {pred.engagementLevel}
                            </span>
                          </>
                        ) : pred.status === 'FACE_NOT_DETECTED' ? (
                          <span className="rounded bg-slate-500/15 border border-slate-500/30 px-1.5 py-0.5 text-[10px] font-medium text-slate-400">
                            Face Not Detected
                          </span>
                        ) : pred.status === 'PROCESSING' ? (
                          <span className="rounded bg-sky-500/15 border border-sky-500/30 px-1.5 py-0.5 text-[10px] font-medium text-sky-400">
                            Buffering ({pred.bufferFrames || '1..32'}/32)
                          </span>
                        ) : (
                          <span className="rounded bg-amber-500/15 border border-amber-500/30 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                            Model Offline
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Progress Bar (Visible only for live predictions) */}
                    <div className="h-1.5 w-full rounded-full bg-white/5 overflow-hidden mb-2">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${isLive && hasScore ? pred.engagementScore : 0}%`,
                          backgroundColor: getGaugeColor(pred.engagementLevel),
                        }}
                      />
                    </div>

                    {/* Confidence and 4-Class Probability Pills */}
                    {isLive && pred.classProbabilities && (
                      <div className="grid grid-cols-4 gap-1 text-[9px] text-center pt-1 border-t border-white/5 text-slate-400">
                        <div>V.Low: {(pred.classProbabilities['Very Low'] * 100).toFixed(0)}%</div>
                        <div>Low: {(pred.classProbabilities['Low'] * 100).toFixed(0)}%</div>
                        <div>High: {(pred.classProbabilities['High'] * 100).toFixed(0)}%</div>
                        <div>V.High: {(pred.classProbabilities['Very High'] * 100).toFixed(0)}%</div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Developer Debug Inspector Panel */}
        <div className="pt-2">
          <EngagementDebugPanel
            currentFeatures={currentFeatures}
            myPrediction={myPrediction}
            modelLoaded={modelLoaded}
            modelVersion={modelVersion}
          />
        </div>

        {/* Privacy Disclosure Notice */}
        <div className="rounded-xl border border-white/5 bg-dark-3/30 p-3 text-[11px] leading-relaxed text-slate-400 flex items-start gap-2.5">
          <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-slate-300">Scientific Video Engagement AI: </span>
            Operates on 16 deterministic geometric facial cues (yaw, pitch, roll, EAR, gaze, motion)
            using a 400,644-parameter Video Temporal Transformer trained on DAiSEE. Raw video is never stored.
          </div>
        </div>
      </div>
    </div>
  );
};

export default EngagementPanel;
