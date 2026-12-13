/**
 * hooks/useEngagement.ts
 * Main frontend hook for Real-Time Video-Only Engagement Analysis.
 *
 * Coordinates:
 * - Real-time extraction of canonical 16-feature visual frames at 8 FPS
 * - Maintenance of chronological 32-frame FIFO sequence window [32, 16]
 * - Emitting video sequence packets via Socket.IO every 2.5 seconds
 * - Listening for 'engagement:update' broadcasts with 4-class DAiSEE results
 * - Enforcing No-Fake Rule: nullable scores when face is absent
 */

import { useState, useEffect, useRef, useCallback } from 'react';
import { io, Socket } from 'socket.io-client';
import { useVideoFeatures } from './useVideoFeatures';
import {
  ParticipantEngagementFeatures,
  EngagementUpdatePayload,
  ParticipantPrediction,
  EngagementLevel,
} from '@/types/engagement';

interface UseEngagementOptions {
  roomId: string | null;
  userId: string;
  username?: string;
  stream: MediaStream | null;
  isMicMuted: boolean;
  isCamOff: boolean;
  transcriptsCount?: number;
  recentWordsCount?: number;
  chatMessagesCount?: number;
  reactionsCount?: number;
  pollVotesCount?: number;
  whiteboardActionsCount?: number;
}

export interface EngagementState {
  meetingScore: number | null;
  meetingLevel: EngagementLevel | null;
  participants: Record<string, ParticipantPrediction>;
  myPrediction: ParticipantPrediction | null;
  modelLoaded: boolean;
  modelVersion: string;
  isEngagementEnabled: boolean;
  toggleEngagement: () => void;
  history: { timestamp: string; meetingScore: number | null }[];
  currentFeatures: ParticipantEngagementFeatures | null;
  lastUpdated: string | null;
}

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:4000';
const EMIT_INTERVAL_MS = 2500; // 2.5 seconds inference cadence

export function useEngagement({
  roomId,
  userId,
  username = 'Participant',
  stream,
  isMicMuted,
  isCamOff,
}: UseEngagementOptions): EngagementState {
  const [isEngagementEnabled, setIsEngagementEnabled] = useState(true);
  const [meetingScore, setMeetingScore] = useState<number | null>(null);
  const [meetingLevel, setMeetingLevel] = useState<EngagementLevel | null>(null);
  const [participants, setParticipants] = useState<Record<string, ParticipantPrediction>>({});
  const [modelLoaded, setModelLoaded] = useState<boolean>(false);
  const [modelVersion, setModelVersion] = useState<string>('none');
  const [history, setHistory] = useState<{ timestamp: string; meetingScore: number | null }[]>([]);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const currentFeaturesRef = useRef<ParticipantEngagementFeatures | null>(null);

  const socketRef = useRef<Socket | null>(null);

  // ── Extract Canonical Video Features & 32-Frame Sequence ──────────────────
  const { videoFeatures, videoMask, getVideoFeatures, getVideoSequence } = useVideoFeatures({
    stream,
    isCamOff,
    enabled: isEngagementEnabled,
    participantId: userId,
  });

  // ── Socket.IO Connection ───────────────────────────────────────────────────
  useEffect(() => {
    if (!roomId) return;

    const socket = io(BACKEND_URL, {
      transports: ['websocket', 'polling'],
      reconnectionAttempts: 5,
      reconnectionDelay: 2000,
    });
    socketRef.current = socket;

    socket.on('connect', () => {
      socket.emit('join-room', {
        roomId,
        userId,
        username,
        preferredLanguage: 'en',
      });
    });

    // Listen for room-level engagement updates
    socket.on('engagement:update', (payload: EngagementUpdatePayload) => {
      if (!payload || payload.roomId !== roomId) return;

      setMeetingScore((prev) => (prev !== payload.meetingScore ? payload.meetingScore : prev));
      setMeetingLevel((prev) => (prev !== payload.meetingLevel ? payload.meetingLevel : prev));
      setParticipants(payload.participants || {});
      setModelLoaded((prev) => (prev !== payload.modelLoaded ? payload.modelLoaded : prev));
      setModelVersion((prev) => (prev !== payload.modelVersion ? payload.modelVersion : prev));
      setLastUpdated(payload.timestamp);

      // Append to rolling history (max 30 snapshots = 1.25 minutes)
      setHistory((prev) => {
        const next = [
          ...prev,
          {
            timestamp: payload.timestamp,
            meetingScore: payload.meetingScore,
          },
        ];
        return next.length > 30 ? next.slice(-30) : next;
      });
    });

    return () => {
      socket.emit('leave-room', { roomId, userId });
      socket.disconnect();
      socketRef.current = null;
    };
  }, [roomId, userId, username]);

  const isCamOffRef = useRef(isCamOff);
  isCamOffRef.current = isCamOff;
  const videoMaskRef = useRef(videoMask);
  videoMaskRef.current = videoMask;

  // ── Emit 32-Frame Canonical Sequence Packets Every 2.5 Seconds ───────────
  useEffect(() => {
    if (!isEngagementEnabled || !roomId || !userId) return;

    const interval = setInterval(() => {
      const socket = socketRef.current;
      if (!socket || !socket.connected) return;

      const vidFeats = getVideoFeatures ? getVideoFeatures() : videoFeatures;
      const seqData = getVideoSequence ? getVideoSequence() : { features: [], mask: [] };

      const packet: ParticipantEngagementFeatures & { roomId: string } = {
        roomId,
        participantId: userId,
        timestamp: new Date().toISOString(),
        video: vidFeats,
        videoMask: isCamOffRef.current ? 0 : videoMaskRef.current,
        videoSequence: seqData.features,
        videoSequenceMask: seqData.mask,
      };

      currentFeaturesRef.current = packet;
      socket.emit('engagement:features', packet);
    }, EMIT_INTERVAL_MS);

    return () => clearInterval(interval);
  }, [
    isEngagementEnabled,
    roomId,
    userId,
    getVideoFeatures,
    getVideoSequence,
  ]);

  const toggleEngagement = useCallback(() => {
    setIsEngagementEnabled((prev) => !prev);
  }, []);

  const myPrediction = participants[userId] || null;

  return {
    meetingScore,
    meetingLevel,
    participants,
    myPrediction,
    modelLoaded,
    modelVersion,
    isEngagementEnabled,
    toggleEngagement,
    history,
    currentFeatures: currentFeaturesRef.current,
    lastUpdated,
  };
}
