import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getAuthUserFromRequest } from '@/lib/get-auth-user';
import { getMeetingSummary, generateAndStoreSummary } from '@/lib/services/meetingSummaryService';

export async function GET(
  req: NextRequest,
  { params }: { params: { id: string } }
) {
  const meetingId = params.id;
  if (!meetingId) {
    return NextResponse.json({ error: 'Meeting ID required' }, { status: 400 });
  }

  // 1. Authenticate user (optional if meeting has already ended)
  const authUser = getAuthUserFromRequest(req);
  const guestIdHeader = req.headers.get('x-guest-id');
  const peerIdHeader = req.headers.get('x-session-peer-id');
  const userId = authUser?.userId || guestIdHeader || peerIdHeader || 'guest';

  try {
    // 2. Load meeting session
    let meeting = await prisma.meetingSession.findUnique({
      where: { id: meetingId },
      include: { participants: true },
    });

    if (!meeting) {
      // Check if summary was already persisted
      const existingSummary = await prisma.meetingSummary.findUnique({ where: { meetingId } });
      if (existingSummary) {
        const summary = await getMeetingSummary(meetingId);
        if (summary) {
          return NextResponse.json({ success: true, summary });
        }
      }

      return NextResponse.json({ error: 'Meeting not found' }, { status: 404 });
    }

    // 3. Retrieve structured summary (or auto-generate if missing)
    let summary = await getMeetingSummary(meetingId);

    if (!summary) {
      try {
        summary = await generateAndStoreSummary(meetingId);
      } catch (genErr) {
        console.warn('[meetings/summary] Auto-generate failed:', genErr);
      }
    }

    if (!summary) {
      return NextResponse.json(
        {
          error: 'Summary not ready',
          meetingStatus: meeting.status,
          message: 'Summary is currently being generated. Please check back shortly.',
        },
        { status: 404 }
      );
    }

    return NextResponse.json({
      success: true,
      summary,
    });
  } catch (error) {
    console.error('[meetings/summary]', error);
    return NextResponse.json({ error: 'Failed to retrieve meeting summary' }, { status: 500 });
  }
}
