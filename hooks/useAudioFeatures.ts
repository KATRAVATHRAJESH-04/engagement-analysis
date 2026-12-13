/**
 * hooks/useAudioFeatures.ts
 * Analyzes audio energy, voice activity detection (VAD), and turn metrics from MediaStream.
 * Computes rolling window statistics without transmitting raw audio.
 */

import { useEffect, useRef, useState } from 'react';
import { AudioFeatures } from '@/types/engagement';

interface UseAudioFeaturesOptions {
  stream: MediaStream | null;
  isMicMuted: boolean;
  enabled?: boolean;
}

const DEFAULT_AUDIO_FEATURES: AudioFeatures = {
  voiceActivity: 0.0,
  speakingRatio: 0.0,
  speakingTurns: 0,
  averageTurnDuration: 0.0,
  audioEnergy: 0.0,
};

const VAD_ENERGY_THRESHOLD = 0.015;

export function useAudioFeatures({
  stream,
  isMicMuted,
  enabled = true,
}: UseAudioFeaturesOptions): {
  audioFeatures: AudioFeatures;
  audioMask: number;
  getAudioFeatures: () => AudioFeatures;
} {
  const featuresRef = useRef<AudioFeatures>(DEFAULT_AUDIO_FEATURES);
  const [audioMask, setAudioMask] = useState<number>(0);

  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);

  // Rolling metrics state over 10-second window
  const windowSamplesRef = useRef<boolean[]>([]); // true = speaking
  const turnsCountRef = useRef<number>(0);
  const wasSpeakingRef = useRef<boolean>(false);
  const currentTurnSamplesRef = useRef<number>(0);
  const turnLengthsRef = useRef<number[]>([]);

  useEffect(() => {
    if (!enabled || isMicMuted || !stream) {
      setAudioMask(0);
      featuresRef.current = DEFAULT_AUDIO_FEATURES;
      return;
    }

    const audioTrack = stream.getAudioTracks()[0];
    if (!audioTrack || !audioTrack.enabled || audioTrack.readyState !== 'live') {
      setAudioMask(0);
      featuresRef.current = DEFAULT_AUDIO_FEATURES;
      return;
    }

    setAudioMask(1);

    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      audioContextRef.current = ctx;

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyserRef.current = analyser;

      const source = ctx.createMediaStreamSource(new MediaStream([audioTrack]));
      source.connect(analyser);
      sourceRef.current = source;
    } catch (err) {
      console.warn('[useAudioFeatures] AudioContext creation failed:', err);
      return;
    }

    const dataArray = new Uint8Array(analyserRef.current?.fftSize || 256);

    // Sample audio every 200ms (5 samples/sec -> 50 samples in 10-sec window)
    const interval = setInterval(() => {
      if (!analyserRef.current) return;

      analyserRef.current.getByteTimeDomainData(dataArray);

      // Compute RMS
      let sumSquares = 0;
      for (let i = 0; i < dataArray.length; i++) {
        const norm = (dataArray[i] - 128) / 128;
        sumSquares += norm * norm;
      }
      const rms = Math.sqrt(sumSquares / dataArray.length);
      const isSpeaking = rms > VAD_ENERGY_THRESHOLD;

      // Track turn transitions
      if (isSpeaking && !wasSpeakingRef.current) {
        turnsCountRef.current += 1;
        currentTurnSamplesRef.current = 1;
      } else if (isSpeaking && wasSpeakingRef.current) {
        currentTurnSamplesRef.current += 1;
      } else if (!isSpeaking && wasSpeakingRef.current) {
        // Turn ended
        if (currentTurnSamplesRef.current > 0) {
          turnLengthsRef.current.push(currentTurnSamplesRef.current * 0.2); // seconds
        }
        currentTurnSamplesRef.current = 0;
      }
      wasSpeakingRef.current = isSpeaking;

      // Maintain rolling 50 samples (10 seconds)
      windowSamplesRef.current.push(isSpeaking);
      if (windowSamplesRef.current.length > 50) {
        windowSamplesRef.current.shift();
      }

      // Compute aggregates
      const samples = windowSamplesRef.current;
      const speakingCount = samples.filter(Boolean).length;
      const speakingRatio = samples.length > 0 ? speakingCount / samples.length : 0;
      const turns = turnsCountRef.current;

      const turnsList = turnLengthsRef.current;
      const avgDuration =
        turnsList.length > 0
          ? turnsList.reduce((a, b) => a + b, 0) / turnsList.length
          : isSpeaking
          ? currentTurnSamplesRef.current * 0.2
          : 0.0;

      // Reset turn counter if older than 10s
      if (turnsList.length > 10) {
        turnLengthsRef.current = turnsList.slice(-10);
      }

      featuresRef.current = {
        voiceActivity: isSpeaking ? 1.0 : 0.0,
        speakingRatio: parseFloat(speakingRatio.toFixed(3)),
        speakingTurns: Math.min(turns, 20),
        averageTurnDuration: parseFloat(avgDuration.toFixed(1)),
        audioEnergy: parseFloat(Math.min(1.0, rms * 5.0).toFixed(3)),
      };
    }, 200);

    return () => {
      clearInterval(interval);
      if (sourceRef.current) {
        sourceRef.current.disconnect();
        sourceRef.current = null;
      }
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close().catch(() => {});
        audioContextRef.current = null;
      }
      analyserRef.current = null;
      windowSamplesRef.current = [];
      turnsCountRef.current = 0;
      wasSpeakingRef.current = false;
      currentTurnSamplesRef.current = 0;
      turnLengthsRef.current = [];
    };
  }, [stream, isMicMuted, enabled]);

  return {
    audioFeatures: featuresRef.current,
    audioMask,
    getAudioFeatures: () => featuresRef.current,
  };
}
