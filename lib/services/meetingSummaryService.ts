import { prisma } from '@/lib/prisma';

export interface MeetingOverviewData {
  meetingId: string;
  title: string;
  hostId: string;
  hostName: string;
  startedAt: string;
  endedAt: string | null;
  durationSeconds: number;
  durationFormatted: string;
  totalParticipants: number;
  summaryText: string;
}

export interface DiscussionPoint {
  id: string;
  speaker: string;
  timestamp: string;
  text: string;
  category?: 'Topic' | 'Action' | 'Decision' | 'Observation';
}

export interface KeyDiscussionPointsData {
  hasSufficientData: boolean;
  emptyNotice?: string;
  points: DiscussionPoint[];
  topicsDetected: string[];
}

export interface ParticipantStat {
  userId: string;
  username: string;
  isHost: boolean;
  joinedAt: string;
  leftAt: string | null;
  durationSeconds: number;
  durationFormatted: string;
  speakingTurns: number;
  speakingDurationSeconds: number;
  speakingDurationFormatted: string;
  micMuted: boolean;
  camOff: boolean;
}

export interface EngagementOverviewData {
  isAvailable: boolean;
  unavailableNotice?: string;
  overallScore: number | null;
  overallLevel: string | null;
  averageFocus: string | null;
  averageParticipation: string | null;
  totalSnapshots: number;
}

export interface ParticipantEngagementStat {
  userId: string;
  username: string;
  hasData: boolean;
  notice?: string;
  engagementScore: number | null;
  engagementLevel: string | null;
  focusLevel: string | null;
  participationLevel: string | null;
  confidence: number | null;
  snapshotCount: number;
}

export interface TrendPoint {
  timeLabel: string;
  minuteOffset: number;
  timestamp: string;
  engagementScore: number;
  snapshotCount: number;
}

export interface TrendsData {
  isAvailable: boolean;
  unavailableNotice?: string;
  points: TrendPoint[];
}

export interface LanguageBarrierData {
  detectedLanguages: string[];
  preferredLanguages: Record<string, string>;
  totalTranscripts: number;
  translatedCaptionsCount: number;
}

export interface StructuredMeetingSummary {
  meetingId: string;
  generatedAt: string;
  overview: MeetingOverviewData;
  keyDiscussionPoints: KeyDiscussionPointsData;
  participants: ParticipantStat[];
  participantStatistics: ParticipantStat[];
  engagementOverview: EngagementOverviewData;
  participantEngagement: ParticipantEngagementStat[];
  trends: TrendsData;
  languageData: LanguageBarrierData;
}

function formatDuration(seconds: number): string {
  if (seconds <= 0) return '0 min';
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  if (hrs > 0) {
    return `${hrs}h ${mins}m`;
  }
  if (mins > 0) {
    return `${mins}m ${secs > 0 ? `${secs}s` : ''}`.trim();
  }
  return `${secs}s`;
}

function scoreToLevel(score: number): string {
  if (score >= 75) return 'Very High';
  if (score >= 50) return 'High';
  if (score >= 25) return 'Low';
  return 'Very Low';
}

const STOP_WORDS = new Set([
  'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'in', 'to', 'for', 'of',
  'with', 'as', 'by', 'that', 'this', 'it', 'from', 'be', 'are', 'was', 'were', 'have',
  'has', 'had', 'do', 'does', 'did', 'but', 'not', 'you', 'we', 'they', 'i', 'me',
  'my', 'our', 'your', 'their', 'he', 'she', 'him', 'her', 'so', 'can', 'will', 'just',
  'about', 'up', 'out', 'if', 'all', 'any', 'also', 'then', 'there', 'what', 'when'
]);

/**
 * Deterministic extractive summarization strictly using REAL conversation text.
 * No external API required, no fake text generated.
 */
function extractDiscussionPoints(
  transcripts: Array<{ id: string; speakerName: string; originalText: string; timestamp: Date }>,
  messages: Array<{ id: string; senderName: string; text: string; timestamp: Date }>
): KeyDiscussionPointsData {
  const combinedItems: Array<{ speaker: string; text: string; timestamp: Date; id: string }> = [
    ...transcripts.map((t) => ({ speaker: t.speakerName || 'Speaker', text: (t.originalText || '').trim(), timestamp: t.timestamp ? new Date(t.timestamp) : new Date(), id: t.id })),
    ...messages.map((m) => ({ speaker: m.senderName || 'Participant', text: (m.text || '').trim(), timestamp: m.timestamp ? new Date(m.timestamp) : new Date(), id: m.id })),
  ].filter((item) => item.text.length > 0);

  if (combinedItems.length === 0) {
    return {
      hasSufficientData: false,
      emptyNotice: 'Insufficient conversation data available to generate discussion points.',
      points: [],
      topicsDetected: [],
    };
  }

  // Count total words across all items
  const totalWords = combinedItems.reduce((acc, item) => acc + item.text.split(/\s+/).filter(Boolean).length, 0);
  if (totalWords < 5) {
    return {
      hasSufficientData: false,
      emptyNotice: 'Insufficient conversation data available to generate discussion points.',
      points: [],
      topicsDetected: [],
    };
  }

  // 1. Term frequency analysis
  const termFrequency = new Map<string, number>();
  combinedItems.forEach((item) => {
    const tokens = item.text.toLowerCase().replace(/[^\w\s]/g, '').split(/\s+/);
    tokens.forEach((token) => {
      if (token.length > 2 && !STOP_WORDS.has(token) && isNaN(Number(token))) {
        termFrequency.set(token, (termFrequency.get(token) || 0) + 1);
      }
    });
  });

  // Extract top frequent topics
  const sortedTopics = Array.from(termFrequency.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([term]) => term.charAt(0).toUpperCase() + term.slice(1));

  // 2. Score sentences deterministically
  const scoredItems = combinedItems.map((item, index) => {
    const tokens = item.text.toLowerCase().replace(/[^\w\s]/g, '').split(/\s+/);
    let score = 0;

    // Word importance score
    tokens.forEach((token) => {
      if (termFrequency.has(token)) {
        score += termFrequency.get(token)!;
      }
    });

    // Cue phrases for action/decision/topic
    const lower = item.text.toLowerCase();
    let category: DiscussionPoint['category'] = 'Topic';

    if (/\b(decide|agreed|confirm|approved|resolved|conclusion)\b/i.test(lower)) {
      score += 5;
      category = 'Decision';
    } else if (/\b(will|shall|todo|action|assign|follow up|next steps)\b/i.test(lower)) {
      score += 4;
      category = 'Action';
    } else if (/\b(note|observe|found|important|status)\b/i.test(lower)) {
      score += 2;
      category = 'Observation';
    }

    // Prefer moderate-length utterances
    if (tokens.length >= 4 && tokens.length <= 45) {
      score += 3;
    }

    return {
      id: item.id || `pt-${index}`,
      speaker: item.speaker,
      timestamp: item.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      text: item.text,
      category,
      score,
      index,
    };
  });

  // Select the top scoring items while preserving chronological flow
  const topCount = Math.min(scoredItems.length, 8);
  const selected = scoredItems
    .sort((a, b) => b.score - a.score)
    .slice(0, topCount)
    .sort((a, b) => a.index - b.index);

  return {
    hasSufficientData: selected.length > 0,
    points: selected.map((s) => ({
      id: s.id,
      speaker: s.speaker,
      timestamp: s.timestamp,
      text: s.text,
      category: s.category,
    })),
    topicsDetected: sortedTopics,
  };
}

/**
 * Core Meeting Summary Service: loads finalized real meeting data,
 * calculates authentic statistics, generates summary, and stores idempotently.
 */
export async function generateAndStoreSummary(meetingId: string): Promise<StructuredMeetingSummary> {
  let meeting = await prisma.meetingSession.findUnique({
    where: { id: meetingId },
    include: {
      participants: true,
      transcripts: { orderBy: { timestamp: 'asc' } },
      messages: { orderBy: { timestamp: 'asc' } },
      snapshots: { orderBy: { timestamp: 'asc' } },
    },
  });

  if (!meeting) {
    try {
      meeting = await prisma.meetingSession.create({
        data: {
          id: meetingId,
          hostId: 'host',
          title: 'Meeting Session',
          startedAt: new Date(),
          status: 'ENDED',
          endedAt: new Date(),
        },
        include: {
          participants: true,
          transcripts: { orderBy: { timestamp: 'asc' } },
          messages: { orderBy: { timestamp: 'asc' } },
          snapshots: { orderBy: { timestamp: 'asc' } },
        },
      });
    } catch (createErr) {
      console.warn('[MeetingSummary] Session auto-create fallback note:', createErr);
      meeting = await prisma.meetingSession.findUnique({
        where: { id: meetingId },
        include: {
          participants: true,
          transcripts: { orderBy: { timestamp: 'asc' } },
          messages: { orderBy: { timestamp: 'asc' } },
          snapshots: { orderBy: { timestamp: 'asc' } },
        },
      });
    }
  }

  if (!meeting) {
    throw new Error(`Meeting session not found: ${meetingId}`);
  }

  // Ensure end time is recorded and meeting status is ENDED
  const startedAt = meeting.startedAt ? new Date(meeting.startedAt) : new Date();
  const endedAt = meeting.endedAt ? new Date(meeting.endedAt) : new Date();
  const durationSeconds = Math.max(0, Math.round((endedAt.getTime() - startedAt.getTime()) / 1000));
  const durationFormatted = formatDuration(durationSeconds);

  if (meeting.status !== 'ENDED' || !meeting.endedAt) {
    try {
      await prisma.meetingSession.update({
        where: { id: meetingId },
        data: {
          status: 'ENDED',
          endedAt,
        },
      });
    } catch (e) {
      console.warn('[MeetingSummary] Could not update meeting endedAt status:', e);
    }
  }

  // 1. Host information lookup
  let hostName = 'Host';
  if (meeting.hostId) {
    try {
      const hostUser = await prisma.user.findUnique({
        where: { id: meeting.hostId },
        select: { username: true },
      });
      if (hostUser?.username) {
        hostName = hostUser.username;
      }
    } catch {}
  }
  if (hostName === 'Host') {
    const cleanHostId = (meeting.hostId || '').replace(/^guest:/, '').replace(/^guest_/, '').toLowerCase();
    const hostParticipant = meeting.participants.find(
      (p) => p.isHost || (cleanHostId && p.userId.replace(/^guest:/, '').replace(/^guest_/, '').toLowerCase() === cleanHostId)
    );
    if (hostParticipant?.username) {
      hostName = hostParticipant.username;
    }
  }

  // 2. Participant sessions calculation
  // Group transcripts by speaker to calculate speaking turns and duration
  const speakerStatsMap = new Map<string, { turns: number; words: number }>();
  for (const t of meeting.transcripts) {
    const text = (t.originalText || '').trim();
    const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
    const keys: string[] = [t.speakerId, t.speakerName].filter(Boolean);
    if (t.speakerId) {
      const stripped = t.speakerId.replace(/^guest:/, '').replace(/^guest_/, '');
      keys.push(stripped);
      keys.push(`guest:${stripped}`);
    }
    for (const key of keys) {
      const existing = speakerStatsMap.get(key) || { turns: 0, words: 0 };
      existing.turns += 1;
      existing.words += words;
      speakerStatsMap.set(key, existing);
    }
  }

  const participantStats: ParticipantStat[] = meeting.participants.map((p) => {
    const pJoined = p.joinedAt ? new Date(p.joinedAt) : startedAt;
    const pLeft = p.leftAt ? new Date(p.leftAt) : endedAt;
    const pDurationSeconds = Math.max(0, Math.round((pLeft.getTime() - pJoined.getTime()) / 1000));

    // Speaking statistics from actual transcripts (with normalized key lookup)
    const cleanId = p.userId.replace(/^guest:/, '').replace(/^guest_/, '');
    const spk =
      speakerStatsMap.get(p.userId) ||
      speakerStatsMap.get(`guest:${cleanId}`) ||
      speakerStatsMap.get(cleanId) ||
      speakerStatsMap.get(p.username) ||
      { turns: 0, words: 0 };
    const speakingTurns = Math.max(p.speakingTurns, spk.turns);
    // Standard conversational speed: ~130 words per minute (2.16 words/sec)
    const speakingSecs = Math.max(p.speakingDuration, Math.round(spk.words / 2.16));

    return {
      userId: p.userId,
      username: p.username,
      isHost: p.isHost || p.userId === meeting.hostId,
      joinedAt: pJoined.toISOString(),
      leftAt: p.leftAt ? new Date(p.leftAt).toISOString() : endedAt.toISOString(),
      durationSeconds: pDurationSeconds,
      durationFormatted: formatDuration(pDurationSeconds),
      speakingTurns,
      speakingDurationSeconds: speakingSecs,
      speakingDurationFormatted: formatDuration(speakingSecs),
      micMuted: p.micMuted,
      camOff: p.camOff,
    };
  });

  const totalParticipants = participantStats.length;

  // 3. Discussion Points (Deterministic Extractive)
  const discussionPointsData = extractDiscussionPoints(meeting.transcripts, meeting.messages);

  // 4. Meeting Overview
  let overviewSummaryText = '';
  if (meeting.transcripts.length > 0) {
    overviewSummaryText = `Meeting held on ${startedAt.toLocaleDateString('en-US', { day: 'numeric', month: 'long', year: 'numeric' })} with ${totalParticipants} participant${totalParticipants === 1 ? '' : 's'}. Recorded ${meeting.transcripts.length} transcript segments across ${durationFormatted}.`;
  } else if (meeting.messages.length > 0) {
    overviewSummaryText = `Meeting held on ${startedAt.toLocaleDateString('en-US', { day: 'numeric', month: 'long', year: 'numeric' })} with ${totalParticipants} participant${totalParticipants === 1 ? '' : 's'} and ${meeting.messages.length} in-meeting chat messages across ${durationFormatted}.`;
  } else {
    overviewSummaryText = `Meeting session finalized on ${startedAt.toLocaleDateString('en-US', { day: 'numeric', month: 'long', year: 'numeric' })} with ${totalParticipants} participant${totalParticipants === 1 ? '' : 's'} across ${durationFormatted}.`;
  }

  const overview: MeetingOverviewData = {
    meetingId: meeting.id,
    title: meeting.title || 'Meeting Session',
    hostId: meeting.hostId,
    hostName,
    startedAt: startedAt.toISOString(),
    endedAt: endedAt.toISOString(),
    durationSeconds,
    durationFormatted,
    totalParticipants,
    summaryText: overviewSummaryText,
  };

  // 5. Engagement Overview — STRICTLY FROM REAL EngagementSnapshot ROWS
  const validSnapshots = meeting.snapshots.filter(
    (s) => s.engagementScore !== null && !isNaN(s.engagementScore)
  );

  let engagementOverview: EngagementOverviewData;
  if (validSnapshots.length === 0) {
    engagementOverview = {
      isAvailable: false,
      unavailableNotice: 'Engagement data unavailable.',
      overallScore: null,
      overallLevel: null,
      averageFocus: null,
      averageParticipation: null,
      totalSnapshots: 0,
    };
  } else {
    const totalScore = validSnapshots.reduce((acc, s) => acc + s.engagementScore, 0);
    const avgScore = Math.round(totalScore / validSnapshots.length);

    // Compute dominant focus and participation levels
    const focusLevels = validSnapshots.map((s) => s.focusLevel).filter(Boolean);
    const participationLevels = validSnapshots.map((s) => s.participationLevel).filter(Boolean);

    engagementOverview = {
      isAvailable: true,
      overallScore: avgScore,
      overallLevel: scoreToLevel(avgScore),
      averageFocus: focusLevels.length > 0 ? focusLevels[Math.floor(focusLevels.length / 2)] : scoreToLevel(avgScore),
      averageParticipation: participationLevels.length > 0 ? participationLevels[Math.floor(participationLevels.length / 2)] : scoreToLevel(avgScore),
      totalSnapshots: validSnapshots.length,
    };
  }

  // 6. Participant Engagement Statistics — per-participant real values
  const participantSnapshotsMap = new Map<string, typeof validSnapshots>();
  validSnapshots.forEach((s) => {
    const list = participantSnapshotsMap.get(s.participantId) || [];
    list.push(s);
    participantSnapshotsMap.set(s.participantId, list);
  });

  const participantEngagement: ParticipantEngagementStat[] = participantStats.map((p) => {
    const pSnaps = participantSnapshotsMap.get(p.userId) || participantSnapshotsMap.get(p.username);
    if (!pSnaps || pSnaps.length === 0) {
      return {
        userId: p.userId,
        username: p.username,
        hasData: false,
        notice: 'Insufficient data',
        engagementScore: null,
        engagementLevel: null,
        focusLevel: null,
        participationLevel: null,
        confidence: null,
        snapshotCount: 0,
      };
    }

    const pTotal = pSnaps.reduce((acc, s) => acc + s.engagementScore, 0);
    const pAvg = Math.round(pTotal / pSnaps.length);
    const lastSnap = pSnaps[pSnaps.length - 1];

    return {
      userId: p.userId,
      username: p.username,
      hasData: true,
      engagementScore: pAvg,
      engagementLevel: scoreToLevel(pAvg),
      focusLevel: lastSnap.focusLevel || scoreToLevel(pAvg),
      participationLevel: lastSnap.participationLevel || scoreToLevel(pAvg),
      confidence: Math.round((pSnaps.reduce((acc, s) => acc + s.confidence, 0) / pSnaps.length) * 100) / 100,
      snapshotCount: pSnaps.length,
    };
  });

  // 7. Focus / Participation Trends — time-series representation
  let trends: TrendsData;
  if (validSnapshots.length === 0) {
    trends = {
      isAvailable: false,
      unavailableNotice: 'Trend data unavailable.',
      points: [],
    };
  } else {
    // Bucket snapshots into 1-minute intervals from startedAt
    const bucketMap = new Map<number, { scores: number[]; timestamp: Date }>();
    validSnapshots.forEach((s) => {
      const snapTime = new Date(s.timestamp).getTime();
      const minuteOffset = Math.max(0, Math.floor((snapTime - startedAt.getTime()) / 60000));
      const bucket = bucketMap.get(minuteOffset) || { scores: [], timestamp: s.timestamp };
      bucket.scores.push(s.engagementScore);
      bucketMap.set(minuteOffset, bucket);
    });

    const sortedMinutes = Array.from(bucketMap.keys()).sort((a, b) => a - b);
    const points: TrendPoint[] = sortedMinutes.map((minute) => {
      const b = bucketMap.get(minute)!;
      const avg = Math.round(b.scores.reduce((a, c) => a + c, 0) / b.scores.length);
      return {
        minuteOffset: minute,
        timeLabel: `${minute} min`,
        timestamp: b.timestamp.toISOString(),
        engagementScore: avg,
        snapshotCount: b.scores.length,
      };
    });

    trends = {
      isAvailable: points.length > 0,
      points,
    };
  }

  // 8. Language Barrier Data
  const detectedLanguages = Array.from(
    new Set(meeting.transcripts.map((t) => t.sourceLanguage).filter(Boolean))
  );
  const preferredLanguages: Record<string, string> = {};

  const translatedCaptionsCount = meeting.transcripts.filter(
    (t) => t.translatedText && t.translatedText !== t.originalText
  ).length;

  const languageData: LanguageBarrierData = {
    detectedLanguages,
    preferredLanguages,
    totalTranscripts: meeting.transcripts.length,
    translatedCaptionsCount,
  };

  // 9. Structured Summary Object
  const summary: StructuredMeetingSummary = {
    meetingId: meeting.id,
    generatedAt: new Date().toISOString(),
    overview,
    keyDiscussionPoints: discussionPointsData,
    participants: participantStats,
    participantStatistics: participantStats,
    engagementOverview,
    participantEngagement,
    trends,
    languageData,
  };

  // 10. Persist idempotently into MeetingSummary table
  const engagementStoragePayload = {
    ...engagementOverview,
    participants: participantEngagement,
  };

  await prisma.meetingSummary.upsert({
    where: { meetingId },
    create: {
      meetingId,
      overview: JSON.stringify(overview),
      keyDiscussionPoints: JSON.stringify(discussionPointsData),
      participantStatistics: JSON.stringify(participantStats),
      engagementOverview: JSON.stringify(engagementStoragePayload),
      trends: JSON.stringify(trends),
      languageData: JSON.stringify(languageData),
      generatedAt: new Date(),
    },
    update: {
      overview: JSON.stringify(overview),
      keyDiscussionPoints: JSON.stringify(discussionPointsData),
      participantStatistics: JSON.stringify(participantStats),
      engagementOverview: JSON.stringify(engagementStoragePayload),
      trends: JSON.stringify(trends),
      languageData: JSON.stringify(languageData),
      generatedAt: new Date(),
    },
  });

  return summary;
}

/**
 * Safe JSON parser with robust fallback handling
 */
export function safeJsonParse<T>(val: any, fallback: T): T {
  if (val === null || val === undefined) return fallback;
  if (typeof val === 'object') return val as T;
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (!trimmed) return fallback;
    try {
      return JSON.parse(trimmed) as T;
    } catch {
      return fallback;
    }
  }
  return fallback;
}

/**
 * Retrieve existing stored summary, or generate if not yet persisted
 */
export async function getMeetingSummary(meetingId: string): Promise<StructuredMeetingSummary | null> {
  const stored = await prisma.meetingSummary.findUnique({
    where: { meetingId },
  });

  if (stored) {
    try {
      const rawOverview = safeJsonParse<any>(stored.overview, {});
      const overview: MeetingOverviewData = {
        meetingId: rawOverview.meetingId || stored.meetingId,
        title: rawOverview.title || 'Meeting Session',
        hostId: rawOverview.hostId || '',
        hostName: rawOverview.hostName || 'Host',
        startedAt: rawOverview.startedAt || new Date().toISOString(),
        endedAt: rawOverview.endedAt || null,
        durationSeconds: Number(rawOverview.durationSeconds) || 0,
        durationFormatted: rawOverview.durationFormatted || '0 min',
        totalParticipants: Number(rawOverview.totalParticipants) || 0,
        summaryText: rawOverview.summaryText || 'Meeting session concluded.',
      };

      const rawKdp = safeJsonParse<any>(stored.keyDiscussionPoints, {});
      const points = Array.isArray(rawKdp.points) ? rawKdp.points : [];
      const topicsDetected = Array.isArray(rawKdp.topicsDetected) ? rawKdp.topicsDetected : [];
      const keyDiscussionPoints: KeyDiscussionPointsData = {
        hasSufficientData: Boolean(rawKdp.hasSufficientData && points.length > 0),
        emptyNotice: rawKdp.emptyNotice || 'Insufficient conversation data available to generate discussion points.',
        points,
        topicsDetected,
      };

      const rawPs = safeJsonParse<any>(stored.participantStatistics, []);
      const participantStatistics: ParticipantStat[] = Array.isArray(rawPs) ? rawPs : [];

      const rawEngagement = safeJsonParse<any>(stored.engagementOverview, {});
      const rawParticipantEngagement = Array.isArray(rawEngagement.participants)
        ? rawEngagement.participants
        : [];
      const { participants: _p, ...engOverviewFields } = rawEngagement;

      const engagementOverview: EngagementOverviewData = {
        isAvailable: Boolean(engOverviewFields.isAvailable),
        unavailableNotice: engOverviewFields.unavailableNotice || 'Engagement data unavailable.',
        overallScore: typeof engOverviewFields.overallScore === 'number' ? engOverviewFields.overallScore : null,
        overallLevel: engOverviewFields.overallLevel || null,
        averageFocus: engOverviewFields.averageFocus || null,
        averageParticipation: engOverviewFields.averageParticipation || null,
        totalSnapshots: Number(engOverviewFields.totalSnapshots) || 0,
      };

      const participantEngagement: ParticipantEngagementStat[] = rawParticipantEngagement;

      const rawTrends = safeJsonParse<any>(stored.trends, {});
      const trendPoints = Array.isArray(rawTrends.points) ? rawTrends.points : [];
      const trends: TrendsData = {
        isAvailable: Boolean(rawTrends.isAvailable && trendPoints.length > 0),
        unavailableNotice: rawTrends.unavailableNotice || 'Trend data unavailable.',
        points: trendPoints,
      };

      const rawLang = safeJsonParse<any>(stored.languageData, {});
      const languageData: LanguageBarrierData = {
        detectedLanguages: Array.isArray(rawLang.detectedLanguages) ? rawLang.detectedLanguages : [],
        preferredLanguages: typeof rawLang.preferredLanguages === 'object' && rawLang.preferredLanguages !== null ? rawLang.preferredLanguages : {},
        totalTranscripts: Number(rawLang.totalTranscripts) || 0,
        translatedCaptionsCount: Number(rawLang.translatedCaptionsCount) || 0,
      };

      const generatedAt = stored.generatedAt
        ? (stored.generatedAt instanceof Date ? stored.generatedAt.toISOString() : new Date(stored.generatedAt).toISOString())
        : new Date().toISOString();

      return {
        meetingId: stored.meetingId,
        generatedAt,
        overview,
        keyDiscussionPoints,
        participants: participantStatistics,
        participantStatistics,
        engagementOverview,
        participantEngagement,
        trends,
        languageData,
      };
    } catch (e) {
      console.error('[MeetingSummaryService] Error parsing stored summary, re-generating:', e);
    }
  }

  // If not stored yet or parse failed, check if meeting session exists or generate
  try {
    return await generateAndStoreSummary(meetingId);
  } catch (genErr) {
    console.warn('[MeetingSummaryService] generateAndStoreSummary failed in getMeetingSummary:', genErr);
    return null;
  }
}
