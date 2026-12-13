import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getAuthUserFromRequest } from '@/lib/get-auth-user';

export async function POST(
  req: NextRequest,
  { params }: { params: { id: string } }
) {
  const meetingId = params.id;
  if (!meetingId) {
    return NextResponse.json({ error: 'Meeting ID required' }, { status: 400 });
  }

  try {
    const body = await req.json();
    const eventType = body.type;

    switch (eventType) {
      case 'session-start': {
        const hostId = body.hostId || 'unknown';
        const title = body.title || 'Instant Meeting';

        const session = await prisma.meetingSession.upsert({
          where: { id: meetingId },
          create: {
            id: meetingId,
            hostId,
            title,
            startedAt: body.startedAt ? new Date(body.startedAt) : new Date(),
            status: 'ACTIVE',
          },
          update: {
            title: title || undefined,
            status: 'ACTIVE',
            endedAt: null,
          },
        });
        return NextResponse.json({ success: true, session });
      }

      case 'participant-join': {
        const { userId, username, isHost, isPersonalRoom } = body;
        if (!userId) {
          return NextResponse.json({ error: 'userId required' }, { status: 400 });
        }

        // Find or create meeting session
        let session = await prisma.meetingSession.findUnique({
          where: { id: meetingId },
        });

        // Determine intended initial hostId
        const initialHostId = isPersonalRoom
          ? meetingId
          : isHost
          ? userId
          : 'pending';

        if (!session) {
          // If the creator joined, set hostId to userId. If a guest joined first, set hostId to 'pending'
          session = await prisma.meetingSession.create({
            data: {
              id: meetingId,
              hostId: initialHostId,
              title: body.title || 'Meeting Session',
              startedAt: new Date(),
              status: 'ACTIVE',
            },
          });
        } else if ((session.hostId === 'pending' || session.hostId === 'unknown') && isHost) {
          // Real host has joined, claim the meeting session
          session = await prisma.meetingSession.update({
            where: { id: meetingId },
            data: { hostId: userId, status: 'ACTIVE', endedAt: null },
          });
        } else if (session.hostId === userId && session.status === 'ENDED') {
          // Host re-activating their meeting session
          session = await prisma.meetingSession.update({
            where: { id: meetingId },
            data: { status: 'ACTIVE', endedAt: null },
          });
        }

        // Authoritatively check if this user is the true host
        const actualIsHost = Boolean(
          session.hostId === userId || (isPersonalRoom && meetingId === userId)
        );

        // Find existing participant session for this user in this meeting
        const existing = await prisma.participantSession.findFirst({
          where: { meetingId, userId },
        });

        let participant;
        if (existing) {
          participant = await prisma.participantSession.update({
            where: { id: existing.id },
            data: {
              username: username || existing.username,
              isHost: actualIsHost,
              leftAt: null, // rejoined
            },
          });
        } else {
          participant = await prisma.participantSession.create({
            data: {
              meetingId,
              userId,
              username: username || 'Participant',
              isHost: actualIsHost,
              joinedAt: body.joinedAt ? new Date(body.joinedAt) : new Date(),
            },
          });
        }
        return NextResponse.json({
          success: true,
          participant,
          isHost: actualIsHost,
          hostId: session.hostId,
        });
      }

      case 'participant-leave': {
        const { userId } = body;
        if (!userId) {
          return NextResponse.json({ error: 'userId required' }, { status: 400 });
        }

        const existing = await prisma.participantSession.findFirst({
          where: { meetingId, userId, leftAt: null },
        });

        if (existing) {
          const leftAt = new Date();
          const durationSeconds = Math.max(
            0,
            Math.round((leftAt.getTime() - existing.joinedAt.getTime()) / 1000)
          );
          await prisma.participantSession.update({
            where: { id: existing.id },
            data: {
              leftAt,
              durationSeconds,
            },
          });
        }
        return NextResponse.json({ success: true });
      }

      case 'participant-update': {
        const { userId, micMuted, camOff } = body;
        if (!userId) {
          return NextResponse.json({ error: 'userId required' }, { status: 400 });
        }

        const existing = await prisma.participantSession.findFirst({
          where: { meetingId, userId },
        });

        if (existing) {
          await prisma.participantSession.update({
            where: { id: existing.id },
            data: {
              micMuted: micMuted !== undefined ? Boolean(micMuted) : existing.micMuted,
              camOff: camOff !== undefined ? Boolean(camOff) : existing.camOff,
            },
          });
        }
        return NextResponse.json({ success: true });
      }

      case 'transcript': {
        const { speakerId, speakerName, originalText, translatedText, sourceLanguage, targetLanguage, timestamp } = body;
        if (!originalText || !originalText.trim()) {
          return NextResponse.json({ success: true }); // ignore empty
        }

        // Ensure session exists
        await prisma.meetingSession.upsert({
          where: { id: meetingId },
          create: {
            id: meetingId,
            hostId: speakerId || 'unknown',
            title: 'Meeting Session',
            startedAt: new Date(),
            status: 'ACTIVE',
          },
          update: {},
        });

        const transcript = await prisma.meetingTranscript.create({
          data: {
            meetingId,
            speakerId: speakerId || 'unknown',
            speakerName: speakerName || 'Speaker',
            originalText: originalText.trim(),
            translatedText: translatedText ? translatedText.trim() : null,
            sourceLanguage: sourceLanguage || 'en',
            targetLanguage: targetLanguage || null,
            timestamp: timestamp ? new Date(timestamp) : new Date(),
          },
        });

        // Update speaker turns in participant session
        if (speakerId) {
          const participant = await prisma.participantSession.findFirst({
            where: { meetingId, userId: speakerId },
          });
          if (participant) {
            const wordCount = originalText.trim().split(/\s+/).filter(Boolean).length;
            const addedSecs = Math.max(1, Math.round(wordCount / 2.16));
            await prisma.participantSession.update({
              where: { id: participant.id },
              data: {
                speakingTurns: { increment: 1 },
                speakingDuration: { increment: addedSecs },
              },
            });
          }
        }

        return NextResponse.json({ success: true, transcriptId: transcript.id });
      }

      case 'message': {
        const { senderId, senderName, text, timestamp } = body;
        if (!text || !text.trim()) {
          return NextResponse.json({ success: true });
        }

        // Ensure session exists
        await prisma.meetingSession.upsert({
          where: { id: meetingId },
          create: {
            id: meetingId,
            hostId: senderId || 'unknown',
            title: 'Meeting Session',
            startedAt: new Date(),
            status: 'ACTIVE',
          },
          update: {},
        });

        const message = await prisma.meetingMessage.create({
          data: {
            meetingId,
            senderId: senderId || 'unknown',
            senderName: senderName || 'Participant',
            text: text.trim(),
            timestamp: timestamp ? new Date(timestamp) : new Date(),
          },
        });

        return NextResponse.json({ success: true, messageId: message.id });
      }

      case 'snapshots': {
        const snapshots = body.snapshots;
        if (!Array.isArray(snapshots) || snapshots.length === 0) {
          return NextResponse.json({ success: true, count: 0 });
        }

        // Ensure session exists
        await prisma.meetingSession.upsert({
          where: { id: meetingId },
          create: {
            id: meetingId,
            hostId: snapshots[0].participantId || 'unknown',
            title: 'Meeting Session',
            startedAt: new Date(),
            status: 'ACTIVE',
          },
          update: {},
        });

        // Filter and insert only valid real snapshots
        const validSnapshots = snapshots.filter(
          (s) =>
            s.participantId &&
            s.engagementScore !== null &&
            !isNaN(s.engagementScore) &&
            typeof s.engagementScore === 'number'
        );

        if (validSnapshots.length > 0) {
          await prisma.$transaction(
            validSnapshots.map((s) =>
              prisma.engagementSnapshot.create({
                data: {
                  meetingId,
                  participantId: s.participantId,
                  engagementScore: s.engagementScore,
                  engagementLevel: s.engagementLevel || 'Low',
                  focusLevel: s.focusLevel || 'Low',
                  participationLevel: s.participationLevel || 'Low',
                  confidence: s.confidence ?? 1.0,
                  modelVersion: s.modelVersion || 'daisee-v2.0',
                  timestamp: s.timestamp ? new Date(s.timestamp) : new Date(),
                },
              })
            )
          );
        }

        return NextResponse.json({ success: true, count: validSnapshots.length });
      }

      default:
        return NextResponse.json({ error: 'Unknown event type' }, { status: 400 });
    }
  } catch (error) {
    console.error('[meetings/record]', error);
    return NextResponse.json({ error: 'Failed to record meeting data' }, { status: 500 });
  }
}
