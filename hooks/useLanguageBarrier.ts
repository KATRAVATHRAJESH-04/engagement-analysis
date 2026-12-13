import { useEffect, useRef, useState, useCallback } from 'react';
import { io, Socket } from 'socket.io-client';
import { DEFAULT_TARGET_LANGUAGE } from '@/constants/languages';

const BACKEND_URL = process.env.NEXT_PUBLIC_SERVER_URL || 'http://localhost:4000';

// How often (ms) to flush and send an audio chunk.
const SEND_INTERVAL_MS = 2000;

export interface CaptionItem {
  id: string;
  speakerId: string;
  speakerName: string;
  sourceLanguage: string;
  targetLanguage: string;
  originalText: string;
  translatedText: string;
  isFinal: boolean;
  timestamp: string;
}

interface UseLanguageBarrierProps {
  meetingId: string;
  localStream: MediaStream | null;
  participantId?: string;
  participantName?: string;
  isMicMuted?: boolean;
}

// ── WAV encoding helper ───────────────────────────────────────────────────────
// Converts a Float32Array (mono, 16kHz) to a self-contained WAV ArrayBuffer.
// WAV is universally supported by PyAV, soundfile, and Whisper — no container
// truncation issues unlike streaming WebM.
function encodeWav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);        // chunk size
  view.setUint16(20, 1, true);         // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  // Convert float32 → int16
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return buffer;
}

export function useLanguageBarrier({
  meetingId,
  localStream,
  participantId = 'local-user',
  participantName = 'You',
  isMicMuted = false,
}: UseLanguageBarrierProps) {
  const [isCaptionsEnabled, setIsCaptionsEnabled] = useState<boolean>(() => {
    if (typeof window !== 'undefined') {
      const stored = localStorage.getItem('yoom_captions_enabled');
      return stored !== null ? stored === 'true' : true;
    }
    return true;
  });
  const [targetLanguage, setTargetLanguage] = useState<string>(DEFAULT_TARGET_LANGUAGE);
  const [speakingLanguage, setSpeakingLanguage] = useState<string>('auto');
  const [activeCaptions, setActiveCaptions] = useState<CaptionItem[]>([]);
  const [isRecording, setIsRecording] = useState<boolean>(false);

  const socketRef = useRef<Socket | null>(null);
  const chunkSeqRef = useRef<number>(0);
  const dismissTimerRef = useRef<NodeJS.Timeout | null>(null);
  const speakingLanguageRef = useRef<string>('auto');

  // Web Audio API refs for WAV capture
  const audioCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);

  useEffect(() => {
    speakingLanguageRef.current = speakingLanguage;
  }, [speakingLanguage]);

  // ── 1. Socket.IO connection ──────────────────────────────────────────────
  useEffect(() => {
    if (!meetingId || meetingId === 'unknown') return;

    const socket = io(BACKEND_URL, {
      transports: ['websocket', 'polling'],
      reconnectionAttempts: 5,
      reconnectionDelay: 2000,
    });
    socketRef.current = socket;

    socket.on('connect', () => {
      socket.emit('join-room', { roomId: meetingId, meetingId, userId: participantId, username: participantName });
      socket.emit('language-barrier:settings', {
        meetingId, targetLanguage, enabled: isCaptionsEnabled, participantId, participantName,
      });
    });

    socket.on('language-barrier:caption', (data: CaptionItem) => {
      console.log('[LanguageBarrier] Caption received:', data);
      const newItem: CaptionItem = { ...data, id: `${data.speakerId}-${Date.now()}-${Math.random()}` };
      setActiveCaptions((prev) => [...prev, newItem].slice(-4));
      // Keep captions visible for 15 seconds (was 7s) so user has plenty of time to read
      if (dismissTimerRef.current) clearTimeout(dismissTimerRef.current);
      dismissTimerRef.current = setTimeout(() => setActiveCaptions([]), 15000);
    });

    return () => {
      if (dismissTimerRef.current) clearTimeout(dismissTimerRef.current);
      socket.emit('leave-room', { roomId: meetingId, userId: participantId });
      socket.disconnect();
      socketRef.current = null;
    };
  }, [meetingId, participantId, participantName]);

  // ── 2. Sync settings ────────────────────────────────────────────────────
  useEffect(() => {
    if (!socketRef.current || !meetingId) return;
    socketRef.current.emit('language-barrier:settings', {
      meetingId, targetLanguage, enabled: isCaptionsEnabled, participantId, participantName,
    });
  }, [meetingId, targetLanguage, isCaptionsEnabled, participantId, participantName]);

  // ── 3. Web Audio API capture — produces raw PCM, encoded to WAV before send ──
  //
  // Why WAV and not WebM?
  //   WebM timeslice blobs from a running MediaRecorder are "open-ended" streams —
  //   libav/PyAV always reports "File ended prematurely" on them.
  //   WAV is a self-contained container: each chunk we send is a complete, valid file
  //   that PyAV, soundfile, and Whisper all decode without errors.
  //
  useEffect(() => {
    let speechBlocks: Float32Array[] = [];
    let leadInBlocks: Float32Array[] = [];
    let inSpeech = false;
    let silenceBlocksAfterSpeech = 0;

    const stopCapture = () => {
      if (processorRef.current) {
        try { processorRef.current.disconnect(); } catch {}
        processorRef.current = null;
      }
      if (sourceRef.current) {
        try { sourceRef.current.disconnect(); } catch {}
        sourceRef.current = null;
      }
      if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
        audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
      }
      speechBlocks = [];
      leadInBlocks = [];
      inSpeech = false;
      silenceBlocksAfterSpeech = 0;
      setIsRecording(false);
    };

    if (!isCaptionsEnabled || isMicMuted || !localStream) {
      stopCapture();
      return;
    }

    const audioTrack = localStream.getAudioTracks()[0];
    if (!audioTrack || audioTrack.readyState !== 'live') {
      setIsRecording(false);
      return;
    }

    let audioCtx: AudioContext;
    try {
      const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
      try {
        audioCtx = new AudioContextClass({ sampleRate: 16000 });
      } catch {
        audioCtx = new AudioContextClass();
      }
      audioCtxRef.current = audioCtx;
    } catch (e) {
      console.error('[LanguageBarrier] AudioContext not available:', e);
      setIsRecording(false);
      return;
    }

    // Hardware sample rate of the AudioContext (e.g. 16000, 44100, 48000)
    const actualSampleRate = audioCtx.sampleRate || 16000;
    const bufferSize = 4096;
    const blockDurationSec = bufferSize / actualSampleRate;

    // Derived thresholds based on exact hardware timing:
    // Natural pause threshold: ~700ms silence
    const silenceBlocksNeeded = Math.max(2, Math.round(0.70 / blockDurationSec));
    // Safety cap: max continuous speech before flushing: ~4.5s
    const maxSpeechBlocks = Math.max(8, Math.round(4.5 / blockDurationSec));
    // Minimum utterance length to constitute coherent speech: ~0.5s
    const minSamplesNeeded = Math.round(actualSampleRate * 0.5);
    // Keep ~0.4s lead-in to prevent clipping first syllables
    const leadInBlocksCount = Math.max(1, Math.round(0.40 / blockDurationSec));

    let noiseFloor = 0.003;

    const source = audioCtx.createMediaStreamSource(new MediaStream([audioTrack]));
    const processor = audioCtx.createScriptProcessor(bufferSize, 1, 1);
    sourceRef.current = source;
    processorRef.current = processor;

    const flushUtterance = () => {
      if (speechBlocks.length === 0 || !socketRef.current?.connected) {
        speechBlocks = [];
        inSpeech = false;
        silenceBlocksAfterSpeech = 0;
        return;
      }

      const totalLen = speechBlocks.reduce((s, c) => s + c.length, 0);
      if (totalLen < minSamplesNeeded) {
        speechBlocks = [];
        inSpeech = false;
        silenceBlocksAfterSpeech = 0;
        return;
      }

      const combined = new Float32Array(totalLen);
      let offset = 0;
      for (const block of speechBlocks) {
        combined.set(block, offset);
        offset += block.length;
      }

      // Check utterance energy across the full accumulated segment
      let sumSq = 0;
      for (let i = 0; i < totalLen; i++) sumSq += combined[i] * combined[i];
      const rms = Math.sqrt(sumSq / totalLen);
      if (rms < 0.004) {
        speechBlocks = [];
        inSpeech = false;
        silenceBlocksAfterSpeech = 0;
        return;
      }

      // Encode as self-contained WAV with the true actual hardware sampleRate
      const wavBuffer = encodeWav(combined, actualSampleRate);

      chunkSeqRef.current += 1;
      const forced = speakingLanguageRef.current;

      // Send raw ArrayBuffer directly over Socket.IO (binary payload)
      socketRef.current.emit('language-barrier:audio', {
        meetingId,
        audioChunk: wavBuffer,
        mimeType: 'audio/wav',
        sequenceNumber: chunkSeqRef.current,
        speakerName: participantName,
        speakerId: participantId,
        forcedLang: forced === 'auto' ? undefined : forced,
      });

      console.log(
        `[LanguageBarrier] Sent utterance #${chunkSeqRef.current} (${wavBuffer.byteLength} bytes, ${(totalLen / actualSampleRate).toFixed(2)}s at ${actualSampleRate}Hz, RMS: ${rms.toFixed(4)}, lang: ${forced})`
      );

      // Reset state for next utterance
      speechBlocks = [];
      inSpeech = false;
      silenceBlocksAfterSpeech = 0;
    };

    processor.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      const block = new Float32Array(input);

      // Measure RMS energy of this block
      let sumSq = 0;
      for (let i = 0; i < block.length; i++) {
        sumSq += block[i] * block[i];
      }
      const blockRms = Math.sqrt(sumSq / block.length);

      // Adaptive speech threshold: sensitive enough for soft speech (>= 0.006)
      // while staying safely above background room noise floor
      const voiceThreshold = Math.max(0.006, noiseFloor * 1.8);
      const isVoice = blockRms >= voiceThreshold;

      if (isVoice) {
        if (!inSpeech) {
          // Speech just started! Prepend lead-in so the first syllable is clean
          inSpeech = true;
          speechBlocks = [...leadInBlocks, block];
        } else {
          speechBlocks.push(block);
        }
        silenceBlocksAfterSpeech = 0;

        // Safety cap for continuous speech
        if (speechBlocks.length >= maxSpeechBlocks) {
          flushUtterance();
        }
      } else {
        // Adapt noise floor slowly during silence
        noiseFloor = Math.min(0.02, noiseFloor * 0.92 + blockRms * 0.08);

        if (inSpeech) {
          // User paused speaking
          speechBlocks.push(block);
          silenceBlocksAfterSpeech += 1;

          // Natural pause reached (~700ms) -> flush utterance cleanly
          if (silenceBlocksAfterSpeech >= silenceBlocksNeeded) {
            flushUtterance();
          }
        } else {
          // Continuous silence -> maintain lead-in buffer
          leadInBlocks.push(block);
          if (leadInBlocks.length > leadInBlocksCount) leadInBlocks.shift();
        }
      }
    };

    source.connect(processor);
    processor.connect(audioCtx.destination);
    setIsRecording(true);

    const resumeAudio = () => {
      if (audioCtx.state === 'suspended') {
        audioCtx.resume().catch(() => {});
      }
    };
    resumeAudio();
    window.addEventListener('pointerdown', resumeAudio, { once: true });
    window.addEventListener('keydown', resumeAudio, { once: true });

    return stopCapture;
  }, [isCaptionsEnabled, isMicMuted, localStream, meetingId, participantId, participantName]);

  const toggleCaptions = useCallback(() => {
    if (audioCtxRef.current && audioCtxRef.current.state === 'suspended') {
      audioCtxRef.current.resume().catch(() => {});
    }
    setIsCaptionsEnabled((prev) => {
      const next = !prev;
      if (typeof window !== 'undefined') {
        localStorage.setItem('yoom_captions_enabled', String(next));
      }
      return next;
    });
  }, []);
  const changeTargetLanguage = useCallback((lang: string) => setTargetLanguage(lang), []);
  const changeSpeakingLanguage = useCallback((lang: string) => setSpeakingLanguage(lang), []);

  return {
    isCaptionsEnabled,
    targetLanguage,
    speakingLanguage,
    activeCaptions,
    isRecording,
    toggleCaptions,
    changeTargetLanguage,
    changeSpeakingLanguage,
  };
}
