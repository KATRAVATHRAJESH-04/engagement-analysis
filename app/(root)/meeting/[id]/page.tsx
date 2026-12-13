'use client';

import { useState } from 'react';
import { useParams } from 'next/navigation';
import Loader from '@/components/Loader';
import { useGuestUser } from '@/hooks/useGuestUser';

import { useGetCallById } from '@/hooks/useGetCallById';
import MeetingSetup from '@/components/MeetingSetup';
import MeetingRoom from '@/components/MeetingRoom';

const MeetingPage = () => {
  const { id } = useParams();
  const { isLoaded } = useGuestUser();
  const { call, isCallLoading } = useGetCallById(id as string);
  const [isSetupComplete, setIsSetupComplete] = useState(false);

  if (!isLoaded || isCallLoading) return <Loader />;

  if (!call) return (
    <p className="text-center text-3xl font-bold text-white">
      Call Not Found
    </p>
  );

  return (
    <main className="h-screen w-full bg-dark-1">
      {!isSetupComplete ? (
        <MeetingSetup setIsSetupComplete={setIsSetupComplete} />
      ) : (
        <MeetingRoom />
      )}
    </main>
  );
};

export default MeetingPage;
