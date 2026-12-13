import { NextRequest, NextResponse } from 'next/server';
import { prisma } from '@/lib/prisma';

export async function GET(
  req: NextRequest,
  { params }: { params: { id: string } }
) {
  const meetingId = params.id;
  if (!meetingId) {
    return NextResponse.json({ error: 'Meeting ID required' }, { status: 400 });
  }

  try {
    const meeting = await prisma.meetingSession.findUnique({
      where: { id: meetingId },
      include: {
        participants: true,
      },
    });

    if (!meeting) {
      return NextResponse.json({ exists: false, meeting: null });
    }

    return NextResponse.json({
      exists: true,
      meeting: {
        id: meeting.id,
        hostId: meeting.hostId,
        title: meeting.title,
        status: meeting.status,
        startedAt: meeting.startedAt,
        endedAt: meeting.endedAt,
        totalParticipants: meeting.participants.length,
      },
    });
  } catch (err: any) {
    console.error('[meetings/get]', err);
    return NextResponse.json({ error: 'Failed to retrieve meeting' }, { status: 500 });
  }
}