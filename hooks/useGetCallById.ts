import { useEffect, useState } from 'react';
import { getMeetingById, MeetingRecord, saveStoredMeeting } from '@/lib/meeting-store';

export const useGetCallById = (id: string | string[]) => {
  const [call, setCall] = useState<MeetingRecord | null>(null);
  const [isCallLoading, setIsCallLoading] = useState(true);

  const callId = Array.isArray(id) ? id[0] : id;

  useEffect(() => {
    if (!callId) return;

    let existing = getMeetingById(callId);
    if (existing) {
      setCall(existing);
      setIsCallLoading(false);
      return;
    }

    // Query backend to check if meeting already exists and who the host is
    fetch(`/api/meetings/${encodeURIComponent(callId)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && data.exists && data.meeting) {
          const remoteRecord: MeetingRecord = {
            id: callId,
            startsAt: data.meeting.startedAt || new Date().toISOString(),
            createdById: data.meeting.hostId || 'host',
            createdByName: 'Host',
            description: data.meeting.title || 'Meeting Session',
          };
          saveStoredMeeting(remoteRecord);
          setCall(remoteRecord);
        } else {
          const newRecord = saveStoredMeeting({
            id: callId,
            startsAt: new Date().toISOString(),
            createdById: 'guest',
            createdByName: 'Guest User',
          });
          setCall(newRecord);
        }
      })
      .catch(() => {
        const fallbackRecord = saveStoredMeeting({
          id: callId,
          startsAt: new Date().toISOString(),
          createdById: 'guest',
          createdByName: 'Guest User',
        });
        setCall(fallbackRecord);
      })
      .finally(() => {
        setIsCallLoading(false);
      });
  }, [callId]);

  return { call, isCallLoading };
};
