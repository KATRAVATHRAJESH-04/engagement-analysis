export interface MeetingRecord {
  id: string;
  startsAt: string;
  endedAt?: string;
  description?: string;
  createdById: string;
  createdByName: string;
  isPersonalRoom?: boolean;
}

const STORAGE_KEY = 'yoom_webrtc_meetings';

export function getStoredMeetings(): MeetingRecord[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch (err) {
    console.error('Error reading stored meetings:', err);
    return [];
  }
}

export function saveStoredMeeting(meeting: MeetingRecord): MeetingRecord {
  if (typeof window === 'undefined') return meeting;
  try {
    const existing = getStoredMeetings();
    const index = existing.findIndex((m) => m.id === meeting.id);
    if (index >= 0) {
      existing[index] = { ...existing[index], ...meeting };
    } else {
      existing.push(meeting);
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(existing));
  } catch (err) {
    console.error('Error saving meeting:', err);
  }
  return meeting;
}

export function getMeetingById(id: string): MeetingRecord | null {
  const meetings = getStoredMeetings();
  return meetings.find((m) => m.id === id) || null;
}
