/**
 * types/engagement.ts
 * TypeScript contract for Real-Time Video-Only Engagement Analysis.
 * Aligns strictly with DAiSEE canonical schema v2.0 and FastAPI backend schemas.
 */

export interface VideoFeatures {
  // 16 Canonical Features (Exact Order 0-15)
  headYaw: number;              // 0: [-90.0, 90.0] degrees
  headPitch: number;            // 1: [-90.0, 90.0] degrees
  headRoll: number;             // 2: [-90.0, 90.0] degrees
  eyeAspectRatioLeft: number;   // 3: [0.0, 1.0]
  eyeAspectRatioRight: number;  // 4: [0.0, 1.0]
  mouthAspectRatio: number;     // 5: [0.0, 1.0]
  approxGazeX: number;          // 6: [-1.0, 1.0]
  approxGazeY: number;          // 7: [-1.0, 1.0]
  eyebrowRaiseLeft: number;     // 8: dimensionless ratio
  eyebrowRaiseRight: number;    // 9: dimensionless ratio
  faceCentroidX: number;        // 10: [0.0, 1.0]
  faceCentroidY: number;        // 11: [0.0, 1.0]
  faceBboxArea: number;         // 12: [0.0, 1.0]
  landmarkMotion: number;       // 13: L2 displacement
  faceQuality: number;          // 14: [0.0, 1.0] geometric in-frame ratio
  facePresent: number;          // 15: 1.0 if face detected, 0.0 otherwise

  // Legacy field aliases for backward compatibility (optional)
  faceConfidence?: number;
  gazeX?: number;
  gazeY?: number;
  eyeOpenness?: number;
  faceVisibility?: number;
  activity?: number;
}

export interface AudioFeatures {
  voiceActivity: number;
  speakingRatio: number;
  speakingTurns: number;
  averageTurnDuration: number;
  audioEnergy: number;
}

export interface TextFeatures {
  wordCount: number;
  questionCount: number;
  responseCount: number;
  chatCount: number;
}

export interface InteractionFeatures {
  reactionCount: number;
  pollVotes: number;
  whiteboardActions: number;
  activeDuration: number;
}

export interface ParticipantEngagementFeatures {
  participantId: string;
  timestamp: string;
  video?: VideoFeatures;
  videoMask?: number;            // 1 if face detected, 0 if camera off or face unavailable
  videoSequence?: number[][];    // [32, 16] raw canonical features for full sequence
  videoSequenceMask?: number[];  // [32] frame masks
  audio?: AudioFeatures;
  audioMask?: number;
  text?: TextFeatures;
  textMask?: number;
  interaction?: InteractionFeatures;
  interactionMask?: number;
}

export interface EngagementBatchRequest {
  meetingId: string;
  participants: ParticipantEngagementFeatures[];
}

// Canonical 4-class DAiSEE ordinal engagement levels.
// ONLY these values are emitted by the Video Temporal Transformer.
export type EngagementLevel =
  | 'Very Low'
  | 'Low'
  | 'High'
  | 'Very High';

// Authoritative prediction status values emitted by the FastAPI serving layer.
export type PredictionStatus =
  | 'LIVE'
  | 'PROCESSING'
  | 'FACE_NOT_DETECTED'
  | 'MODEL_NOT_LOADED'
  | 'low_confidence'
  | 'error';

export interface ParticipantPrediction {
  participantId: string;
  timestamp: string;
  status: PredictionStatus;
  engagementScore: number | null;    // Strictly null if no face or still processing
  engagementLevel: EngagementLevel | null;
  confidence: number | null;
  classProbabilities?: Record<string, number> | null;
  focusLevel?: EngagementLevel | null;
  participationLevel?: EngagementLevel | null;
  modelVersion: string;
  featureSchemaVersion?: string;
  bufferFrames?: number | null;
}

export interface EngagementUpdatePayload {
  roomId: string;
  meetingScore: number | null;       // Mean score across LIVE participants, null if none
  meetingLevel: EngagementLevel | null;
  participants: Record<string, ParticipantPrediction>;
  timestamp: string;
  modelLoaded: boolean;
  modelVersion: string;
}

export interface MeetingEngagementSummary {
  meetingId: string;
  averageScore: number | null;
  peakScore: number | null;
  lowestScore: number | null;
  averageFocus: EngagementLevel | null;
  averageParticipation: EngagementLevel | null;
  totalSnapshots: number;
  durationMinutes: number;
  participantSummaries: {
    participantId: string;
    averageScore: number | null;
    dominantLevel: EngagementLevel | null;
    snapshotCount: number;
  }[];
}
