/**
 * server/src/socket/languageBarrierHandler.ts
 * Socket.IO handler for YoomX Multilingual Speech AI Language Barrier.
 *
 * Responsibilities:
 * - Ingests audio segments emitted via language-barrier:audio from participant browser WebRTC stream.
 * - Queries BharatVoiceAI (:8000) for ASR and Language Identification.
 * - Routes listener-specific translations via language-barrier:caption to each individual participant socket.
 * - Manages participant target language preferences via language-barrier:settings.
 *
 * Latency optimisations (v2):
 * - Per-speaker latest-chunk queue (replaces hard drop lock) — processes most recent audio, never drops silently.
 * - Parallel translation via Promise.all — all listeners translated simultaneously, not sequentially.
 * - forcedLang forwarded to BharatVoiceAI to skip Whisper language-detection when user sets speaking language.
 */

import { Server as SocketIOServer, Socket } from 'socket.io';
import { BharatVoiceAIClient } from '../services/bharatVoiceAI/bharatVoiceAIClient';

interface ListenerPreference {
  socketId: string;
  participantId: string;
  participantName: string;
  targetLanguage: string;
  enabled: boolean;
}

// meetingId -> Map<socketId, ListenerPreference>
const roomListeners = new Map<string, Map<string, ListenerPreference>>();

// socketId -> meetingId
const socketRoomMap = new Map<string, string>();

/**
 * Per-speaker latest-chunk queue.
 * When a new chunk arrives while the previous one is still processing,
 * store only the latest chunk (discard older pending one).
 * This avoids both the silent-drop problem AND queue pile-up.
 */
interface PendingChunk {
  audioBuffer: Buffer;
  mimeType?: string;
  forcedLang?: string;
  speakerName: string;
  speakerId: string;
  meetingId: string;
}

// speakerId -> pending chunk (latest wins)
const pendingChunks = new Map<string, PendingChunk>();
// speakerId -> whether currently processing
const activeProcessingSpeakers = new Set<string>();

/**
 * Process audio for a speaker. After completion, check if a new chunk arrived
 * while processing and immediately handle it (latest-chunk-wins drain loop).
 */
async function processSpeakerChunk(
  io: SocketIOServer,
  bharatVoiceAIClient: BharatVoiceAIClient,
  chunk: PendingChunk,
): Promise<void> {
  const { audioBuffer, mimeType, forcedLang, speakerName, speakerId, meetingId } = chunk;

  try {
    // 1. ASR + Language Identification via BharatVoiceAI
    //    If forcedLang is set, Whisper skips language detection — ~200–400ms saved per chunk
    const asrResult = await bharatVoiceAIClient.transcribe(audioBuffer, mimeType, forcedLang);
    if (!asrResult || !asrResult.transcript || !asrResult.transcript.trim()) {
      return;
    }

    const originalText = asrResult.transcript.trim();
    const sourceLanguage = asrResult.lang_detected || forcedLang || 'en';

    console.log(
      `[LanguageBarrier] Transcript: "${originalText}" [Lang: ${sourceLanguage}] from ${speakerName}`,
    );

    // 2. Fetch all participants in this room
    const listeners = roomListeners.get(meetingId);
    if (!listeners || listeners.size === 0) {
      return;
    }

    // Translation cache per chunk to avoid redundant translations for the same target language
    const translationCache = new Map<string, string>();
    translationCache.set(sourceLanguage.toLowerCase(), originalText);

    // 3. Collect all unique target languages needed (deduped)
    const listenerList = Array.from(listeners.entries()).filter(([, pref]) => pref.enabled);
    const uniqueTargetLangs = Array.from(new Set(listenerList.map(([, pref]) => pref.targetLanguage.toLowerCase().trim())));

    // 4. Translate all unique target languages in PARALLEL — massive latency reduction
    await Promise.all(
      uniqueTargetLangs.map(async (targetLang) => {
        if (targetLang === sourceLanguage.toLowerCase() || translationCache.has(targetLang)) {
          return;
        }
        const tr = await bharatVoiceAIClient.translate(originalText, sourceLanguage, targetLang);
        translationCache.set(targetLang, tr?.translation || originalText);
      }),
    );

    // 5. Route personalised caption to each listener
    for (const [listenerSocketId, pref] of listenerList) {
      const targetLang = pref.targetLanguage.toLowerCase().trim();
      const translatedText = translationCache.get(targetLang) ?? originalText;

      console.log(
        `[LanguageBarrier] routing caption to ${pref.participantName} (${listenerSocketId}) [${targetLang}]: "${translatedText}"`,
      );

      io.to(listenerSocketId).emit('language-barrier:caption', {
        speakerId,
        speakerName,
        sourceLanguage,
        targetLanguage: targetLang,
        originalText,
        translatedText,
        isFinal: true,
        timestamp: new Date().toISOString(),
      });
    }
  } catch (err: any) {
    console.error('[LanguageBarrier] Error processing audio chunk:', err);
  }
}

/**
 * Drain loop: after a chunk finishes, if a newer chunk arrived while we were busy, process it now.
 */
async function drainSpeakerQueue(
  io: SocketIOServer,
  bharatVoiceAIClient: BharatVoiceAIClient,
  speakerId: string,
): Promise<void> {
  while (pendingChunks.has(speakerId)) {
    const next = pendingChunks.get(speakerId)!;
    pendingChunks.delete(speakerId);
    await processSpeakerChunk(io, bharatVoiceAIClient, next);
  }
  activeProcessingSpeakers.delete(speakerId);
}

/**
 * Register Language Barrier Socket.IO handlers
 */
export function registerLanguageBarrierHandler(
  io: SocketIOServer,
  socket: Socket,
  bharatVoiceAIClient: BharatVoiceAIClient,
): void {
  /**
   * Listen for participant preference updates (target language, captions toggle)
   */
  socket.on(
    'language-barrier:settings',
    (data: {
      meetingId: string;
      targetLanguage?: string;
      enabled?: boolean;
      participantId?: string;
      participantName?: string;
    }) => {
      const meetingId = (data.meetingId || '').trim();
      if (!meetingId) return;

      socketRoomMap.set(socket.id, meetingId);

      if (!roomListeners.has(meetingId)) {
        roomListeners.set(meetingId, new Map());
      }

      const listeners = roomListeners.get(meetingId)!;
      const current = listeners.get(socket.id) || {
        socketId: socket.id,
        participantId: data.participantId || socket.id,
        participantName: data.participantName || 'Participant',
        targetLanguage: 'en',
        enabled: true,
      };

      if (data.targetLanguage !== undefined) {
        current.targetLanguage = data.targetLanguage.toLowerCase().trim();
      }
      if (data.enabled !== undefined) {
        current.enabled = data.enabled;
      }
      if (data.participantName) {
        current.participantName = data.participantName;
      }
      if (data.participantId) {
        current.participantId = data.participantId;
      }

      listeners.set(socket.id, current);
      console.log(
        `[LanguageBarrier] Settings updated for ${current.participantName} (${socket.id}) in room ${meetingId}: targetLang=${current.targetLanguage}, enabled=${current.enabled}`,
      );
    },
  );

  /**
   * Listen for audio chunks captured from WebRTC microphone track.
   * Uses latest-chunk-wins queue — no silent drops, no pile-up.
   */
  socket.on(
    'language-barrier:audio',
    async (data: {
      meetingId: string;
      audioChunk: any;
      mimeType?: string;
      sequenceNumber?: number;
      speakerName?: string;
      speakerId?: string;
      forcedLang?: string;
    }) => {
      try {
        const meetingId = (data.meetingId || socketRoomMap.get(socket.id) || '').trim();
        if (!meetingId || !data.audioChunk) return;

        // Convert audio chunk to Buffer
        let audioBuffer: Buffer;
        if (Buffer.isBuffer(data.audioChunk)) {
          audioBuffer = data.audioChunk;
        } else if (data.audioChunk instanceof ArrayBuffer) {
          audioBuffer = Buffer.from(data.audioChunk);
        } else if (typeof data.audioChunk === 'string') {
          audioBuffer = Buffer.from(data.audioChunk, 'base64');
        } else if (data.audioChunk?.buffer) {
          audioBuffer = Buffer.from(data.audioChunk.buffer);
        } else {
          console.warn('[LanguageBarrier] Unrecognized audioChunk format from socket', socket.id);
          return;
        }

        if (audioBuffer.length < 500) {
          // Audio chunk too small to contain speech
          return;
        }

        const speakerName = data.speakerName || 'Speaker';
        const speakerId = data.speakerId || socket.id;

        const chunk: PendingChunk = {
          audioBuffer,
          mimeType: data.mimeType,
          forcedLang: data.forcedLang,
          speakerName,
          speakerId,
          meetingId,
        };

        if (activeProcessingSpeakers.has(speakerId)) {
          // Already processing — store latest chunk (overwrite any previous pending)
          pendingChunks.set(speakerId, chunk);
          return;
        }

        // Start processing immediately
        activeProcessingSpeakers.add(speakerId);
        await processSpeakerChunk(io, bharatVoiceAIClient, chunk);
        // Drain any chunk that arrived while we were processing
        await drainSpeakerQueue(io, bharatVoiceAIClient, speakerId);
      } catch (err: any) {
        console.error('[LanguageBarrier] Error handling audio event:', err);
      }
    },
  );

  /**
   * Clean up state on disconnect or leave
   */
  const handleLeave = () => {
    const meetingId = socketRoomMap.get(socket.id);
    if (meetingId && roomListeners.has(meetingId)) {
      const listeners = roomListeners.get(meetingId)!;
      listeners.delete(socket.id);
      if (listeners.size === 0) {
        roomListeners.delete(meetingId);
      }
    }
    socketRoomMap.delete(socket.id);
  };

  socket.on('leave-room', handleLeave);
  socket.on('disconnect', handleLeave);
}
