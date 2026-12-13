import { NextRequest } from 'next/server';
import { signalingBus, SignalMessage } from '@/lib/webrtc-signaling';

export const dynamic = 'force-dynamic';

export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url);
  const roomId = searchParams.get('roomId');
  const peerId = searchParams.get('peerId');
  const username = searchParams.get('username') || 'Guest';
  const isHost = searchParams.get('isHost') === 'true';

  if (!roomId || !peerId) {
    return new Response('Missing roomId or peerId', { status: 400 });
  }

  let cleanup: (() => void) | null = null;

  const stream = new ReadableStream({
    start(controller) {
      signalingBus.addClient(roomId, peerId, username, controller, isHost);

      cleanup = () => {
        signalingBus.removeClient(roomId, peerId);
      };
    },
    cancel() {
      if (cleanup) cleanup();
    },
  });

  req.signal.addEventListener('abort', () => {
    if (cleanup) cleanup();
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
    },
  });
}

export async function POST(req: NextRequest) {
  try {
    const message: SignalMessage = await req.json();
    if (!message.roomId || !message.senderId) {
      return new Response('Invalid signal payload', { status: 400 });
    }

    signalingBus.sendSignal(message);
    return new Response('{"success":true}', {
      headers: { 'Content-Type': 'application/json' },
    });
  } catch (error) {
    console.error('Error handling signaling POST:', error);
    return new Response('Internal Server Error', { status: 500 });
  }
}
