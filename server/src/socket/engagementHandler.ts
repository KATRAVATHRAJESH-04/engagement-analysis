/**
 * server/src/socket/engagementHandler.ts
 * Socket.IO handler for Real-Time Video-Only Engagement Analysis.
 *
 * Responsibilities:
 * - Collects incoming canonical video features from clients (8 FPS, 32-frame sequences)
 * - Periodically (every 2.5s) batches participant features per room and queries EngagementService
 * - Calculates aggregated meeting score and level (strictly from LIVE participants)
 * - Emits 'engagement:update' to all participants in the room
 * - Safely handles disconnects, timeouts, and errors without affecting call stability
 */

import { Server as SocketIOServer, Socket } from 'socket.io';
import { EngagementService } from '../services/EngagementService';
import {
  ParticipantEngagementFeatures,
  EngagementUpdatePayload,
  ParticipantPrediction,
  EngagementLevel,
} from '../types/engagement';

// roomId -> Map<participantId, ParticipantEngagementFeatures>
const roomFeatures = new Map<string, Map<string, ParticipantEngagementFeatures>>();

// roomId -> NodeJS.Timeout
const roomTimers = new Map<string, NodeJS.Timeout>();

// socketId -> { roomId: string, participantId: string }
const socketParticipantMap = new Map<string, { roomId: string; participantId: string }>();

// roomId -> boolean (in-flight inference lock)
const roomInFlight = new Map<string, boolean>();

// Interval at which we trigger batch predictions (2.5 seconds)
const BATCH_INTERVAL_MS = parseInt(process.env.ENGAGEMENT_INTERVAL_MS || '2500', 10);

/**
 * Maps averaged numeric meeting score (0-100) to 4-class EngagementLevel for presentation.
 * Note: Individual participant predictions come directly from Transformer argmax.
 */
function scoreToLevel(score: number): EngagementLevel {
  if (score >= 75) return 'Very High';
  if (score >= 50) return 'High';
  if (score >= 25) return 'Low';
  return 'Very Low';
}

/**
 * Process and broadcast engagement predictions for a specific room
 */
async function processRoomEngagement(
  io: SocketIOServer,
  roomId: string,
  engagementService: EngagementService,
): Promise<void> {
  if (roomInFlight.get(roomId)) {
    return;
  }

  const participantsMap = roomFeatures.get(roomId);
  if (!participantsMap || participantsMap.size === 0) {
    return;
  }

  roomInFlight.set(roomId, true);
  const participants = Array.from(participantsMap.values());

  try {
    const result = await engagementService.predictEngagement({
      meetingId: roomId,
      participants,
    });

    const predictionsMap: Record<string, ParticipantPrediction> = {};
    let totalScore = 0;
    let validCount = 0;

    for (const pred of result.predictions) {
      predictionsMap[pred.participantId] = pred;

      // Only valid live scores contribute to the meeting average
      if (
        (pred.status === 'LIVE' || pred.status === 'low_confidence') &&
        pred.engagementScore !== null &&
        !isNaN(pred.engagementScore)
      ) {
        totalScore += pred.engagementScore;
        validCount++;
      }
    }

    const meetingScore = validCount > 0 ? Math.round(totalScore / validCount) : null;
    const meetingLevel = meetingScore !== null ? scoreToLevel(meetingScore) : null;
    console.log(
      `[AI_BATCH] roomId=${roomId} participants=${participants.length} meetingScore=${meetingScore} level=${meetingLevel} model=${result.modelVersion}`
    );

    const updatePayload: EngagementUpdatePayload = {
      roomId,
      meetingScore,
      meetingLevel,
      participants: predictionsMap,
      timestamp: new Date().toISOString(),
      modelLoaded: result.modelLoaded,
      modelVersion: result.modelVersion,
    };

    // Broadcast update to all participants in the room
    io.to(roomId).emit('engagement:update', updatePayload);

    // Asynchronously record real engagement snapshots to database
    const liveSnapshots = result.predictions
      .filter((p) => (p.status === 'LIVE' || p.status === 'low_confidence') && p.engagementScore !== null)
      .map((p) => ({
        participantId: p.participantId,
        engagementScore: p.engagementScore,
        engagementLevel: p.engagementLevel,
        focusLevel: p.focusLevel || p.engagementLevel,
        participationLevel: p.participationLevel || p.engagementLevel,
        confidence: p.confidence,
        modelVersion: result.modelVersion,
        timestamp: p.timestamp || new Date().toISOString(),
      }));

    if (liveSnapshots.length > 0) {
      const clientUrl = process.env.CLIENT_URL || 'http://localhost:3000';
      fetch(`${clientUrl}/api/meetings/${encodeURIComponent(roomId)}/record`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: 'snapshots',
          snapshots: liveSnapshots,
        }),
      }).catch(() => {});
    }
  } catch (err) {
    console.error(`[EngagementHandler] Error processing room ${roomId}:`, err);
  } finally {
    roomInFlight.set(roomId, false);
  }
}

/**
 * Ensure the periodic prediction loop is running for this room
 */
function ensureRoomTimer(
  io: SocketIOServer,
  roomId: string,
  engagementService: EngagementService,
): void {
  if (roomTimers.has(roomId)) return;

  const timer = setInterval(() => {
    // If room is empty, clear interval
    const participants = roomFeatures.get(roomId);
    if (!participants || participants.size === 0) {
      clearInterval(timer);
      roomTimers.delete(roomId);
      roomFeatures.delete(roomId);
      return;
    }

    processRoomEngagement(io, roomId, engagementService).catch((err) => {
      console.error(`[EngagementHandler] Timer tick error for room ${roomId}:`, err);
    });
  }, BATCH_INTERVAL_MS);

  roomTimers.set(roomId, timer);
}

/**
 * Register engagement socket event listeners
 */
export function registerEngagementHandler(
  io: SocketIOServer,
  socket: Socket,
  engagementService: EngagementService,
): void {
  socket.on(
    'join-room',
    (data: { roomId?: string; meetingId?: string; userId?: string }) => {
      const meetingId = (data.meetingId || data.roomId || '').trim();
      if (meetingId) {
        socket.join(meetingId);
        if (data.userId) {
          socketParticipantMap.set(socket.id, { roomId: meetingId, participantId: data.userId });
        }
      }
    },
  );

  /**
   * engagement:features event — client sends periodic extracted canonical video features
   */
  socket.on(
    'engagement:features',
    (data: ParticipantEngagementFeatures & { roomId: string }) => {
      try {
        const { roomId, participantId } = data;
        if (!roomId || !participantId) return;

        socketParticipantMap.set(socket.id, { roomId, participantId });

        if (!roomFeatures.has(roomId)) {
          roomFeatures.set(roomId, new Map());
        }

        // Store latest features and sequence for this participant
        roomFeatures.get(roomId)!.set(participantId, {
          participantId: data.participantId,
          timestamp: data.timestamp || new Date().toISOString(),
          video: data.video,
          videoMask: data.videoMask ?? 1,
          videoSequence: data.videoSequence,
          videoSequenceMask: data.videoSequenceMask,
        });

        // Ensure timer is active
        ensureRoomTimer(io, roomId, engagementService);
      } catch (err) {
        console.error('[EngagementHandler] Error receiving engagement:features:', err);
      }
    },
  );

  /**
   * Handle room cleanup when participant leaves
   */
  socket.on('leave-room', (data: { roomId: string; userId?: string }) => {
    const info = socketParticipantMap.get(socket.id);
    const roomId = data?.roomId || info?.roomId;
    const participantId = data?.userId || info?.participantId;
    if (roomId && participantId) {
      cleanupParticipant(roomId, participantId);
    }
    socketParticipantMap.delete(socket.id);
  });

  socket.on('disconnect', () => {
    const info = socketParticipantMap.get(socket.id);
    if (info) {
      cleanupParticipant(info.roomId, info.participantId);
      socketParticipantMap.delete(socket.id);
    }
  });
}

function cleanupParticipant(roomId: string, participantId: string): void {
  const participants = roomFeatures.get(roomId);
  if (participants) {
    participants.delete(participantId);
    if (participants.size === 0) {
      const timer = roomTimers.get(roomId);
      if (timer) {
        clearInterval(timer);
        roomTimers.delete(roomId);
      }
      roomFeatures.delete(roomId);
      roomInFlight.delete(roomId);
    }
  }
}
