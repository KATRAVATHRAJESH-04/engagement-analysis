import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';
import { getAuthUserFromRequest } from '@/lib/get-auth-user';
import { generateAndStoreSummary } from '@/lib/services/meetingSummaryService';

export async function POST(
  req: NextRequest,
  { params }: { params: { id: string } }
) {
  const meetingId = params.id;
  if (!meetingId) {
    return NextResponse.json({ error: 'Meeting ID required' }, { status: 400 });
  }

  const authUser = getAuthUserFromRequest(req);
  const guestIdHeader = req.headers.get('x-guest-id');
  const peerIdHeader = req.headers.get('x-session-peer-id');
  const userId = authUser?.userId || guestIdHeader || peerIdHeader || 'guest';

  try {
    let meeting = await prisma.meetingSession.findUnique({
      where: { id: meetingId },
      include: { participants: true },
    });

    if (!meeting) {
      return NextResponse.json({ error: 'Meeting not found' }, { status: 404 });
    }

    const summary = await generateAndStoreSummary(meetingId);

    return NextResponse.json({
      success: true,
      summary,
    });
  } catch (error: any) {
    console.error('[meetings/summary/retry]', error);
    return NextResponse.json({ error: error?.message || 'Failed to retry summary generation' }, { status: 500 });
  }
}
