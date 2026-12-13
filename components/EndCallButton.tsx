'use client';

import { useWebRTC } from '@/providers/WebRTCContext';
import { Button } from './ui/button';
import { useRouter } from 'next/navigation';

const EndCallButton = () => {
  const { leaveRoom } = useWebRTC();
  const router = useRouter();

  const endCall = () => {
    leaveRoom();
    router.push('/');
  };

  return (
    <Button onClick={endCall} className="bg-red-600 hover:bg-red-700 text-white rounded-2xl px-4 py-2 text-xs font-semibold">
      End call for everyone
    </Button>
  );
};

export default EndCallButton;
