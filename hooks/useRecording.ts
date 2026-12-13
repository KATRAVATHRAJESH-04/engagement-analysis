'use client';

import { useState, useRef, useCallback, useEffect } from 'react';
import { saveRecording } from '@/lib/recording-store';

interface UseRecordingOptions {
  stream: MediaStream | null;
  meetingId: string;
  meetingTitle?: string;
}

interface UseRecordingReturn {
  isRecording: boolean;
  recordingDuration: number; // seconds
  startRecording: () => void;
  stopRecording: () => Promise<void>;
  error: string | null;
}

export function useRecording({
  stream,
  meetingId,
  meetingTitle = 'Meeting Recording',
}: UseRecordingOptions): UseRecordingReturn {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingDuration, setRecordingDuration] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startTimeRef = useRef<Date | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  const startRecording = useCallback(() => {
    if (!stream) {
      setError('No media stream available to record.');
      return;
    }

    try {
      // Pick best supported MIME type
      const mimeType = [
        'video/webm;codecs=vp9,opus',
        'video/webm;codecs=vp8,opus',
        'video/webm',
        'video/mp4',
      ].find((type) => MediaRecorder.isTypeSupported(type)) || '';

      if (!mimeType) {
        setError('Recording is not supported in this browser.');
        return;
      }

      const mediaRecorder = new MediaRecorder(stream, {
        mimeType,
        videoBitsPerSecond: 1_500_000, // 1.5 Mbps
        audioBitsPerSecond: 128_000,   // 128 kbps
      });

      chunksRef.current = [];
      mediaRecorderRef.current = mediaRecorder;
      startTimeRef.current = new Date();

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onerror = () => {
        setError('Recording failed unexpectedly.');
        setIsRecording(false);
        if (timerRef.current) clearInterval(timerRef.current);
      };

      // Collect chunks every second for reliable recording
      mediaRecorder.start(1000);
      setIsRecording(true);
      setRecordingDuration(0);
      setError(null);

      // Live duration timer
      timerRef.current = setInterval(() => {
        setRecordingDuration((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      console.error('Failed to start recording:', err);
      setError('Could not start recording.');
    }
  }, [stream]);

  const stopRecording = useCallback(async () => {
    return new Promise<void>((resolve) => {
      if (!mediaRecorderRef.current || mediaRecorderRef.current.state === 'inactive') {
        resolve();
        return;
      }

      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }

      mediaRecorderRef.current.onstop = async () => {
        try {
          const endTime = new Date();
          const startTime = startTimeRef.current || endTime;
          const durationSeconds = Math.round(
            (endTime.getTime() - startTime.getTime()) / 1000
          );

          const mimeType = mediaRecorderRef.current?.mimeType || 'video/webm';
          const blob = new Blob(chunksRef.current, { type: mimeType });

          if (blob.size > 0) {
            const recording = {
              id: crypto.randomUUID(),
              meetingId,
              title: meetingTitle,
              startedAt: startTime.toISOString(),
              endedAt: endTime.toISOString(),
              durationSeconds,
              sizeBytes: blob.size,
              mimeType,
              blob,
            };

            await saveRecording(recording);
            console.log(
              `[Recording] Saved "${meetingTitle}" — ${durationSeconds}s, ${(blob.size / 1024 / 1024).toFixed(1)} MB`
            );
          }
        } catch (err) {
          console.error('[Recording] Failed to save:', err);
          setError('Failed to save recording.');
        }

        chunksRef.current = [];
        setIsRecording(false);
        setRecordingDuration(0);
        resolve();
      };

      mediaRecorderRef.current.stop();
    });
  }, [meetingId, meetingTitle]);

  return { isRecording, recordingDuration, startRecording, stopRecording, error };
}
