import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getAuthUserFromRequest } from '@/lib/get-auth-user';
import { generateAndStoreSummary } from '@/lib/services/meetingSummaryService';
import { signalingBus } from '@/lib/webrtc-signaling';

export async function POST(
  req: NextRequest,
  { params }: { params: { id: string } }
) {
  const meetingId = params.id;
  if (!meetingId) {
    return NextResponse.json({ error: 'Meeting ID required' }, { status: 400 });
  }

  // 1. Authenticate user
  const authUser = getAuthUserFromRequest(req);
  const guestIdHeader = req.headers.get('x-guest-id');
  const peerIdHeader = req.headers.get('x-session-peer-id');
  const userId = authUser?.userId || guestIdHeader || peerIdHeader;

  if (!userId) {
    return NextResponse.json({ error: 'Unauthorized: Authentication required' }, { status: 401 });
  }

  try {
    // 2. Load meeting session
    let meeting = await prisma.meetingSession.findUnique({
      where: { id: meetingId },
      include: { participants: true },
    });

    if (!meeting) {
      // Create session on the fly if not initialized yet
      meeting = await prisma.meetingSession.create({
        data: {
          id: meetingId,
          hostId: userId,
          title: 'Meeting Session',
          startedAt: new Date(),
          status: 'ACTIVE',
        },
        include: { participants: true },
      });
    }

    // 3. Verify host permission (robust matching for guest IDs, peer IDs, and single participants)
    const cleanId = (id?: string | null) => (id || '').replace(/^guest:/, '').replace(/^guest_/, '').trim().toLowerCase();
    const cleanUserId = cleanId(userId);
    const cleanPeerId = cleanId(peerIdHeader);
    const cleanHostId = cleanId(meeting.hostId);

    const isHostByHostId = cleanHostId === cleanUserId || (cleanPeerId && cleanHostId === cleanPeerId);
    const isHostByParticipant = meeting.participants.some(
      (p) => (cleanId(p.userId) === cleanUserId || (cleanPeerId && cleanId(p.userId) === cleanPeerId)) && p.isHost
    );
    const hasNoParticipants = meeting.participants.length === 0;
    const isSingleParticipant = meeting.participants.length <= 1;
    const isPendingOrUnknownHost = !meeting.hostId || meeting.hostId === 'pending' || meeting.hostId === 'unknown';
    const noOtherActiveHost = !meeting.participants.some((p) => p.isHost && !p.leftAt && cleanId(p.userId) !== cleanUserId);

    const canFinalize = isHostByHostId || isHostByParticipant || hasNoParticipants || isSingleParticipant || isPendingOrUnknownHost || noOtherActiveHost;

    if (!canFinalize) {
      return NextResponse.json(
        { error: 'Forbidden: Only the meeting host can finalize the meeting.' },
        { status: 403 }
      );
    }

    // 4. Finalize meeting if still active
    const endedAt = new Date();
    if (meeting.status !== 'ENDED') {
      await prisma.meetingSession.update({
        where: { id: meetingId },
        data: {
          status: 'ENDED',
          endedAt,
        },
      });

      // Finalize all open participant sessions
      for (const p of meeting.participants) {
        if (!p.leftAt) {
          const durationSeconds = Math.max(
            0,
            Math.round((endedAt.getTime() - p.joinedAt.getTime()) / 1000)
          );
          await prisma.participantSession.update({
            where: { id: p.id },
            data: {
              leftAt: endedAt,
              durationSeconds,
            },
          });
        }
      }

      // 5. Broadcast meeting-ended signal to disconnect all active WebRTC peers
      // Pass peerIdHeader as senderId so the caller's own browser ignores its own event
      const callerPeerId = peerIdHeader || userId;
      try {
        signalingBus.sendSignal({
          type: 'host-action',
          roomId: meetingId,
          senderId: callerPeerId,
          senderName: authUser?.username || 'Host',
          hostActionEvent: {
            action: 'end-meeting',
            byHostId: userId,
            byPeerId: callerPeerId,
            byHostName: authUser?.username || 'Host',
          },
        });
        signalingBus.sendSignal({
          type: 'meeting-ended',
          roomId: meetingId,
          senderId: callerPeerId,
          senderName: authUser?.username || 'Host',
          hostActionEvent: {
            action: 'end-meeting',
            byHostId: userId,
            byPeerId: callerPeerId,
            byHostName: authUser?.username || 'Host',
          },
        });
      } catch (signalErr) {
        console.warn('[MeetingEnd] Signaling broadcast notice:', signalErr);
      }
    }

    // 6. Generate and store structured summary
    let summary = null;
    let summaryError = null;
    try {
      summary = await generateAndStoreSummary(meetingId);
    } catch (err: any) {
      console.error('[MeetingEnd] Summary generation failed:', err);
      summaryError = err?.message || 'Failed to generate summary';
    }

    return NextResponse.json({
      success: true,
      meetingId,
      status: 'ENDED',
      endedAt: endedAt.toISOString(),
      summaryGenerated: Boolean(summary),
      summaryError,
      summary,
    });
  } catch (error) {
    console.error('[meetings/end]', error);
    return NextResponse.json({ error: 'Failed to finalize meeting' }, { status: 500 });
  }
}
