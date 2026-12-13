import { useEffect, useState } from 'react';
import { getStoredMeetings, MeetingRecord } from '@/lib/meeting-store';
import { useGuestUser } from './useGuestUser';

export const useGetCalls = () => {
  const { user } = useGuestUser();
  const [meetings, setMeetings] = useState<MeetingRecord[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    if (typeof window !== 'undefined') {
      const stored = getStoredMeetings();
      setMeetings(stored);
      setIsLoading(false);
    }
  }, [user?.id]);

  const now = new Date();

  const endedCalls = meetings.filter((meeting) => {
    return (meeting.startsAt && new Date(meeting.startsAt) < now) || !!meeting.endedAt;
  });

  const upcomingCalls = meetings.filter((meeting) => {
    return meeting.startsAt && new Date(meeting.startsAt) >= now;
  });

  return { endedCalls, upcomingCalls, callRecordings: [], isLoading };
};