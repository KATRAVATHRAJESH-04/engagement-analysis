'use client';

import React, { createContext, useContext, useEffect, useRef, useState, ReactNode, useCallback, useMemo } from 'react';
import { useGuestUser } from '@/hooks/useGuestUser';
import {
  SignalMessage,
  PeerInfo,
  CaptionSignalEvent,
  ChatMessageEvent,
  ReactionEvent,
  HandRaiseEvent,
  WhiteboardDrawEvent,
  HostActionEvent,
  PinTileEvent,
  PollData,
} from '@/lib/webrtc-signaling';
import { saveStoredMeeting, getMeetingById } from '@/lib/meeting-store';

export interface RemotePeer {
  peerId: string;
  username: string;
  stream: MediaStream;
  isMicMuted: boolean;
  isCamOff: boolean;
  isSpeaking: boolean;
  isHost?: boolean;
}

export interface ChatMessage {
  id: string;
  senderId: string;
  senderName: string;
  text: string;
  timestamp: number;
}

export interface FloatingReaction {
  id: string;
  senderId: string;
  senderName: string;
  emoji: string;
  timestamp: number;
}

export type CallingState = 'IDLE' | 'JOINING' | 'JOINED' | 'LEFT';

type CaptionEventListener = (event: CaptionSignalEvent) => void;
type WhiteboardEventListener = (event: WhiteboardDrawEvent) => void;

interface WebRTCContextType {
  roomId: string | null;
  callingState: CallingState;
  localStream: MediaStream | null;
  remotePeers: RemotePeer[];
  isMicMuted: boolean;
  isCamOff: boolean;
  isScreenSharing: boolean;
  activeSpeakerId: string | null;
  pinnedSpeakerId: string | null;
  setPinnedSpeakerId: (id: string | null) => void;
  toggleMicrophone: () => void;
  toggleCamera: () => void;
  toggleScreenShare: () => Promise<void>;
  joinRoom: (id: string, initialStream?: MediaStream) => Promise<void>;
  leaveRoom: () => void;
  participantsCount: number;
  localPeerId: string;
  onCaptionEvent: (listener: CaptionEventListener) => () => void;

  // Zoom & Google Meet Features
  raisedHands: Map<string, boolean>;
  isHandRaised: boolean;
  toggleHandRaise: () => Promise<void>;

  chatMessages: ChatMessage[];
  sendChatMessage: (text: string) => Promise<void>;
  unreadChatCount: number;
  resetUnreadChatCount: () => void;

  recentReactions: FloatingReaction[];
  sendReaction: (emoji: string) => Promise<void>;

  sendWhiteboardDraw: (draw: WhiteboardDrawEvent) => Promise<void>;
  onWhiteboardEvent: (listener: WhiteboardEventListener) => () => void;

  muteParticipant: (targetUserId: string) => Promise<void>;
  muteAllParticipants: () => Promise<void>;
  kickParticipant: (targetUserId: string) => Promise<void>;
  kickedNotice: string | null;

  // Live Polls
  polls: PollData[];
  createPoll: (question: string, options: string[]) => Promise<void>;
  votePoll: (pollId: string, optionId: string) => Promise<void>;
  endPoll: (pollId: string) => Promise<void>;

  // Host Status & Meeting Finalization
  isHost: boolean;
  hostId: string | null;
  endMeeting: () => Promise<{ success: boolean; meetingId?: string; summary?: any; error?: string }>;
}

const WebRTCContext = createContext<WebRTCContextType | null>(null);

const ICE_SERVERS: RTCConfiguration = {
  iceServers: [
    { urls: 'stun:stun.l.google.com:19302' },
    { urls: 'stun:stun1.l.google.com:19302' },
    { urls: 'stun:stun2.l.google.com:19302' },
    { urls: 'stun:stun3.l.google.com:19302' },
  ],
};

// Conferencing-oriented camera constraints (HD 720p capable, balanced aspect ratio)
const VIDEO_CONSTRAINTS: MediaStreamConstraints = {
  audio: true,
  video: {
    width: { ideal: 1280, max: 1280 },
    height: { ideal: 720, max: 720 },
    frameRate: { ideal: 24, max: 30 },
    facingMode: 'user',
  },
};

// Configurable adaptive bitrate tiers based on mesh participant scale
const getTargetBitrateForPeerCount = (peerCount: number): number => {
  if (peerCount <= 2) return 1_500_000; // 1.5 Mbps for 1:1 HD quality
  if (peerCount <= 4) return 800_000;   // 800 kbps for 3-4 participants
  if (peerCount <= 6) return 500_000;   // 500 kbps for 5-6 participants
  return 350_000;                       // 350 kbps for 7-8+ participants
};

const configureVideoSender = async (pc: RTCPeerConnection, peerCount: number) => {
  try {
    const senders = pc.getSenders();
    const videoSender = senders.find((s) => s.track && s.track.kind === 'video');
    if (!videoSender) return;

    const params = videoSender.getParameters();
    if (!params.encodings || params.encodings.length === 0) {
      params.encodings = [{}];
    }
    const maxBitrate = getTargetBitrateForPeerCount(peerCount);
    params.encodings[0].maxBitrate = maxBitrate;
    params.degradationPreference = 'balanced';
    await videoSender.setParameters(params);
  } catch (err) {
    // Fail gracefully on browsers or synthetic tracks without throwing
    console.warn('[WEBRTC] Could not set sender parameters:', err);
  }
};

export const WebRTCProvider = ({ children }: { children: ReactNode }) => {
  const { user } = useGuestUser();
  const [roomId, setRoomId] = useState<string | null>(null);
  const [callingState, setCallingState] = useState<CallingState>('IDLE');
  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
  const [remotePeersMap, setRemotePeersMap] = useState<Map<string, RemotePeer>>(new Map());
  const [isMicMuted, setIsMicMuted] = useState(false);
  const [isCamOff, setIsCamOff] = useState(false);
  const [isScreenSharing, setIsScreenSharing] = useState(false);
  const [activeSpeakerId, setActiveSpeakerId] = useState<string | null>(null);
  const [pinnedSpeakerId, setPinnedSpeakerId] = useState<string | null>(null);
  const [raisedHands, setRaisedHands] = useState<Map<string, boolean>>(new Map());
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [unreadChatCount, setUnreadChatCount] = useState<number>(0);
  const [recentReactions, setRecentReactions] = useState<FloatingReaction[]>([]);
  const [kickedNotice, setKickedNotice] = useState<string | null>(null);
  const [polls, setPolls] = useState<PollData[]>([]);
  const [isHost, setIsHost] = useState<boolean>(false);
  const [hostId, setHostId] = useState<string | null>(null);
  const isHostRef = useRef<boolean>(false);
  const hostIdRef = useRef<string | null>(null);
  const peerIsHostMapRef = useRef<Map<string, boolean>>(new Map());

  // Unique per-tab session peer ID — prevents signaling collision when multiple
  // browser windows share the same user.id (same account or guest_id in localStorage)
  const sessionPeerIdRef = useRef<string>('');
  if (!sessionPeerIdRef.current) {
    sessionPeerIdRef.current = `peer_${Math.random().toString(36).slice(2, 10)}_${Date.now().toString(36)}`;
  }

  // ICE candidate buffer: queue candidates that arrive before setRemoteDescription
  const iceCandidateBufferRef = useRef<Map<string, RTCIceCandidateInit[]>>(new Map());

  // Canvas synthetic video stream (fallback when camera hardware is locked by another browser)
  const canvasStreamRef = useRef<MediaStream | null>(null);
  const canvasAnimFrameRef = useRef<number | null>(null);
  const canvasIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const peerConnectionsRef = useRef<Map<string, RTCPeerConnection>>(new Map());
  const eventSourceRef = useRef<EventSource | null>(null);
  const localStreamRef = useRef<MediaStream | null>(null);
  const captionListenersRef = useRef<Set<CaptionEventListener>>(new Set());
  const whiteboardListenersRef = useRef<Set<WhiteboardEventListener>>(new Set());
  const screenTrackRef = useRef<MediaStreamTrack | null>(null);
  const cameraVideoTrackRef = useRef<MediaStreamTrack | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const audioAnalysersRef = useRef<
    Map<string, { source: MediaStreamAudioSourceNode; analyser: AnalyserNode; dataArray: Uint8Array; stream: MediaStream }>
  >(new Map());
  const outgoingCandidateQueueRef = useRef<Map<string, any[]>>(new Map());
  const candidateFlushTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Helper: create a named canvas synthetic video stream (animated placeholder)
  const createCanvasVideoStream = (label: string): MediaStream => {
    if (canvasIntervalRef.current) {
      clearInterval(canvasIntervalRef.current);
      canvasIntervalRef.current = null;
    }
    if (canvasAnimFrameRef.current !== null) {
      cancelAnimationFrame(canvasAnimFrameRef.current);
      canvasAnimFrameRef.current = null;
    }

    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext('2d')!;
    let frame = 0;

    const draw = () => {
      frame++;
      const hue = (frame * 0.7) % 360;
      const grad = ctx.createLinearGradient(0, 0, 640, 480);
      grad.addColorStop(0, `hsl(${hue}, 40%, 12%)`);
      grad.addColorStop(1, `hsl(${(hue + 80) % 360}, 50%, 18%)`);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 640, 480);

      // Glowing avatar circle
      ctx.beginPath();
      ctx.arc(320, 195, 68, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(59, 130, 246, 0.25)';
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#60a5fa';
      ctx.stroke();

      // Initials
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 38px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText((label.slice(0, 2) || 'U').toUpperCase(), 320, 195);

      // Participant Name
      ctx.font = 'bold 22px sans-serif';
      ctx.fillText(label, 320, 295);

      // Subtitle
      ctx.font = '14px sans-serif';
      ctx.fillStyle = '#93c5fd';
      ctx.fillText('Virtual Camera (Physical camera in use)', 320, 325);

      // Live frame / timestamp — guarantees viewer sees continuous motion
      ctx.font = '12px monospace';
      ctx.fillStyle = '#94a3b8';
      const timeStr = new Date().toLocaleTimeString();
      ctx.fillText(`LIVE STREAM • ${timeStr}`, 320, 360);
    };

    draw();
    // Use interval to guarantee frame generation even when tab is backgrounded!
    canvasIntervalRef.current = setInterval(draw, 1000 / 20); // 20 fps constant stream
    const stream = canvas.captureStream(20);
    (stream as any).isSynthetic = true;
    stream.getVideoTracks().forEach((t) => {
      (t as any).isSynthetic = true;
    });
    canvasStreamRef.current = stream;
    return stream;
  };

  // Persistent AudioContext accessor
  const getOrCreateAudioContext = (): AudioContext | null => {
    try {
      if (typeof window === 'undefined') return null;
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return null;

      if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
        audioContextRef.current = new AudioCtx();
      }
      if (audioContextRef.current.state === 'suspended') {
        audioContextRef.current.resume().catch(() => {});
      }
      return audioContextRef.current;
    } catch (e) {
      console.warn('[WEBRTC] Failed to get/create AudioContext:', e);
      return null;
    }
  };

  // Attach a peer's audio stream to the persistent AudioContext analyzer graph
  const attachAudioStream = (peerId: string, stream: MediaStream | null) => {
    if (!stream || stream.getAudioTracks().length === 0) return;

    const existing = audioAnalysersRef.current.get(peerId);
    if (existing && existing.stream === stream) return; // already attached

    if (existing) {
      try {
        existing.source.disconnect();
      } catch {}
      audioAnalysersRef.current.delete(peerId);
    }

    const audioCtx = getOrCreateAudioContext();
    if (!audioCtx) return;

    try {
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      audioAnalysersRef.current.set(peerId, {
        source,
        analyser,
        dataArray: new Uint8Array(analyser.frequencyBinCount),
        stream,
      });
    } catch (e) {
      console.warn(`[WEBRTC] Could not setup audio analyzer for ${peerId}:`, e);
    }
  };

  // Detach a peer's audio stream from analyzer graph
  const detachAudioStream = (peerId: string) => {
    const existing = audioAnalysersRef.current.get(peerId);
    if (existing) {
      try {
        existing.source.disconnect();
      } catch {}
      audioAnalysersRef.current.delete(peerId);
    }
  };

  // Synchronize localStreamRef & attach local audio to analyzer
  useEffect(() => {
    localStreamRef.current = localStream;
    if (localStream) {
      attachAudioStream(sessionPeerIdRef.current || 'local', localStream);
    }
  }, [localStream]);

  // Audio level analyzer loop for active speaker detection (persistent, no re-creation)
  useEffect(() => {
    if (callingState !== 'JOINED') {
      audioAnalysersRef.current.forEach(({ source }) => {
        try {
          source.disconnect();
        } catch {}
      });
      audioAnalysersRef.current.clear();
      setActiveSpeakerId(null);
      return;
    }

    const interval = setInterval(() => {
      let maxVolume = 0;
      let speaker: string | null = null;

      audioAnalysersRef.current.forEach(({ analyser, dataArray }, peerId) => {
        analyser.getByteFrequencyData(dataArray);
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) {
          sum += dataArray[i];
        }
        const average = sum / dataArray.length;
        if (average > 15 && average > maxVolume) {
          maxVolume = average;
          speaker = peerId;
        }
      });

      // Avoid unnecessary re-renders: only update state if active speaker actually changed
      setActiveSpeakerId((prev) => (prev !== speaker ? speaker : prev));
    }, 400);

    return () => {
      clearInterval(interval);
    };
  }, [callingState]);

  const sendSignal = async (msg: SignalMessage) => {
    try {
      await fetch('/api/signaling', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(msg),
      });
    } catch (err) {
      console.error('Error sending signal:', err);
    }
  };

  // Helper: drain buffered ICE candidates for a peer
  const drainIceCandidateBuffer = async (pc: RTCPeerConnection, peerId: string) => {
    const buffer = iceCandidateBufferRef.current.get(peerId);
    if (buffer && buffer.length > 0) {
      console.log(`[WEBRTC] draining ${buffer.length} buffered ICE candidates for ${peerId}`);
      for (const cand of buffer) {
        try {
          await pc.addIceCandidate(new RTCIceCandidate(cand));
        } catch (e) {
          console.warn('[WEBRTC] Error adding buffered ICE candidate:', e);
        }
      }
      iceCandidateBufferRef.current.delete(peerId);
    }
  };

  const flushOutgoingCandidates = (currentRoomId: string) => {
    if (outgoingCandidateQueueRef.current.size === 0) return;
    outgoingCandidateQueueRef.current.forEach((candidates, targetId) => {
      if (candidates.length > 0) {
        sendSignal({
          type: 'ice-candidate',
          roomId: currentRoomId,
          senderId: sessionPeerIdRef.current,
          targetId,
          candidates,
        });
      }
    });
    outgoingCandidateQueueRef.current.clear();
  };

  const createPeerConnection = (targetId: string, targetUsername: string, currentRoomId: string, targetIsHost?: boolean) => {
    if (targetIsHost !== undefined) {
      peerIsHostMapRef.current.set(targetId, targetIsHost);
    }

    if (peerConnectionsRef.current.has(targetId)) {
      if (targetIsHost !== undefined) {
        setRemotePeersMap((prev) => {
          const next = new Map(prev);
          const p = next.get(targetId);
          if (p && p.isHost !== targetIsHost) {
            next.set(targetId, { ...p, isHost: targetIsHost });
          }
          return next;
        });
      }
      return peerConnectionsRef.current.get(targetId)!;
    }

    console.log(`[WEBRTC] creating peer connection for participant: ${targetId} (${targetUsername}) isHost=${targetIsHost}`);
    const pc = new RTCPeerConnection(ICE_SERVERS);
    peerConnectionsRef.current.set(targetId, pc);
    // Initialize ICE candidate buffer for this peer
    if (!iceCandidateBufferRef.current.has(targetId)) {
      iceCandidateBufferRef.current.set(targetId, []);
    }

    // Add local tracks
    if (localStreamRef.current) {
      localStreamRef.current.getTracks().forEach((track) => {
        console.log(`[WEBRTC] addTrack: ${track.kind} (${track.label}) to connection with ${targetId}`);
        pc.addTrack(track, localStreamRef.current!);
      });
      const totalParticipants = peerConnectionsRef.current.size + 1;
      configureVideoSender(pc, totalParticipants);
    }

    // Re-tune active video senders across all peer connections for current scale
    const totalParticipants = peerConnectionsRef.current.size + 1;
    peerConnectionsRef.current.forEach((activePc) => {
      configureVideoSender(activePc, totalParticipants);
    });

    // Handle incoming remote stream tracks
    pc.ontrack = (event) => {
      console.log(`[WEBRTC] remote track received from ${targetId}: ${event.track.kind} (${event.track.id})`);
      const incomingStream = (event.streams && event.streams[0]) || null;

      setRemotePeersMap((prev) => {
        const next = new Map(prev);
        const existing = next.get(targetId);

        let streamToUse = incomingStream || existing?.stream;
        if (!streamToUse) {
          streamToUse = new MediaStream([event.track]);
        } else if (!streamToUse.getTracks().some((t) => t.id === event.track.id)) {
          streamToUse.addTrack(event.track);
        }

        if (streamToUse) {
          attachAudioStream(targetId, streamToUse);
        }

        console.log(`[WEBRTC] remote stream assigned to participant: ${targetId} (audio=${streamToUse.getAudioTracks().length}, video=${streamToUse.getVideoTracks().length})`);

        const resolvedIsHost = targetIsHost !== undefined
          ? targetIsHost
          : (peerIsHostMapRef.current.get(targetId) ?? existing?.isHost ?? false);

        next.set(targetId, {
          peerId: targetId,
          username: targetUsername || existing?.username || 'Participant',
          stream: streamToUse,
          isMicMuted: existing?.isMicMuted || false,
          isCamOff: existing?.isCamOff || false,
          isSpeaking: existing?.isSpeaking || false,
          isHost: resolvedIsHost,
        });
        return next;
      });
    };

    // Handle ICE candidates — batch into outgoing queue to avoid HTTP flood
    pc.onicecandidate = (event) => {
      if (event.candidate) {
        const queue = outgoingCandidateQueueRef.current.get(targetId) || [];
        queue.push(event.candidate.toJSON());
        outgoingCandidateQueueRef.current.set(targetId, queue);

        if (!candidateFlushTimerRef.current) {
          candidateFlushTimerRef.current = setTimeout(() => {
            candidateFlushTimerRef.current = null;
            flushOutgoingCandidates(currentRoomId);
          }, 60);
        }
      }
    };

    pc.onconnectionstatechange = () => {
      console.log(`[WEBRTC] connection state changed for ${targetId}: ${pc.connectionState}`);
      if (pc.connectionState === 'disconnected' || pc.connectionState === 'failed' || pc.connectionState === 'closed') {
        console.log(`[WEBRTC] participant disconnected: ${targetId}`);
        removePeer(targetId);
      }
    };

    return pc;
  };

  const removePeer = (peerId: string) => {
    detachAudioStream(peerId);
    const pc = peerConnectionsRef.current.get(peerId);
    if (pc) {
      pc.close();
      peerConnectionsRef.current.delete(peerId);
    }
    iceCandidateBufferRef.current.delete(peerId);
    outgoingCandidateQueueRef.current.delete(peerId);
    setRemotePeersMap((prev) => {
      const next = new Map(prev);
      next.delete(peerId);
      return next;
    });
    // Dynamically re-tune remaining senders for new peer count
    const remainingCount = peerConnectionsRef.current.size + 1;
    peerConnectionsRef.current.forEach((activePc) => {
      configureVideoSender(activePc, remainingCount);
    });
  };

  const joinRoom = async (id: string, initialStream?: MediaStream) => {
    if (!user.id && !sessionPeerIdRef.current) return;
    setCallingState('JOINING');
    setRoomId(id);

    const myPeerId = sessionPeerIdRef.current;
    const displayName = user.username || 'Guest User';

    try {
      // 0. Check if meeting has already ended
      setKickedNotice(null);
      try {
        const checkRes = await fetch(`/api/meetings/${encodeURIComponent(id)}`);
        if (checkRes.ok) {
          const checkData = await checkRes.json();
          if (checkData.exists && checkData.meeting?.status === 'ENDED') {
            setKickedNotice('This meeting has already ended.');
            setCallingState('IDLE');
            return;
          }
        }
      } catch (e) {
        // Pre-check network error: ignore and proceed
      }

      // Check if user is the local creator of this meeting
      const isPersonalRoom = typeof window !== 'undefined' && (
        window.location.search.includes('personal=true') ||
        (user.id && id === user.id)
      );
      const storedMeeting = getMeetingById(id);
      const isLocalCreator = Boolean(
        (isPersonalRoom && (user.id ? id === user.id : true)) ||
        (user.id && storedMeeting?.createdById === user.id) ||
        (storedMeeting?.createdById && storedMeeting.createdById !== 'guest' && storedMeeting.createdById === user.id)
      );

      // Record participant join in DB and obtain authoritative host status
      let determinedIsHost = isLocalCreator;
      try {
        const recordRes = await fetch(`/api/meetings/${encodeURIComponent(id)}/record`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            type: 'participant-join',
            userId: user.id || myPeerId,
            username: displayName,
            isHost: isLocalCreator,
            isPersonalRoom,
          }),
        });

        if (recordRes.ok) {
          const recordData = await recordRes.json();
          determinedIsHost = Boolean(recordData.isHost);
          setIsHost(determinedIsHost);
          isHostRef.current = determinedIsHost;
          if (recordData.hostId) {
            setHostId(recordData.hostId);
            hostIdRef.current = recordData.hostId;
          }
        } else {
          setIsHost(determinedIsHost);
          isHostRef.current = determinedIsHost;
        }
      } catch (recErr) {
        console.warn('[WEBRTC] Could not record participant join:', recErr);
        setIsHost(determinedIsHost);
        isHostRef.current = determinedIsHost;
      }

      // Save room to stored meetings only with correct creator
      if (determinedIsHost) {
        saveStoredMeeting({
          id,
          startsAt: new Date().toISOString(),
          createdById: user.id || myPeerId,
          createdByName: displayName,
        });
      }

      // Acquire camera stream
      // Priority 1: reuse preview stream handed over from MeetingSetup (avoids hardware lock cycle)
      // Priority 2: fresh getUserMedia
      // Priority 3: audio-only + synthetic canvas video (so Browser B always has a video track)
      let stream: MediaStream;

      if (initialStream && initialStream.active) {
        // Reuse the green room preview stream directly
        stream = initialStream;
        console.log('[WEBRTC] reusing preview stream handed over from MeetingSetup');
      } else {
        console.log('[WEBRTC] getUserMedia started');
        try {
          stream = await navigator.mediaDevices.getUserMedia(VIDEO_CONSTRAINTS);
          console.log('[WEBRTC] local stream acquired (audio+video)');
        } catch (e) {
          console.warn('[WEBRTC] Could not access camera (may be locked by another browser session). Trying audio-only + canvas fallback.', e);
          let audioStream: MediaStream | null = null;
          try {
            audioStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
            console.log('[WEBRTC] local stream acquired (audio only, adding canvas video)');
          } catch (e2) {
            console.warn('[WEBRTC] Could not access microphone either. Using empty audio + canvas fallback.', e2);
            audioStream = new MediaStream();
          }
          // Create animated canvas video track so we always publish a video track
          const canvasStream = createCanvasVideoStream(displayName);
          stream = new MediaStream([
            ...audioStream.getAudioTracks(),
            ...canvasStream.getVideoTracks(),
          ]);
          console.log('[WEBRTC] canvas synthetic video track added as fallback');
        }
      }

      const videoTracks = stream.getVideoTracks();
      const audioTracks = stream.getAudioTracks();
      console.log(`[WEBRTC] local video tracks: ${videoTracks.length} | audio tracks: ${audioTracks.length}`);
      videoTracks.forEach(t => console.log(`[WEBRTC]   video track: ${t.label} enabled=${t.enabled} readyState=${t.readyState}`));

      setLocalStream(stream);
      localStreamRef.current = stream;
      if (typeof window !== 'undefined') {
        (window as any).__localStream = stream;
      }

      const videoTrack = stream.getVideoTracks()[0];
      if (videoTrack) cameraVideoTrackRef.current = videoTrack;

      // Connect to SSE signaling server using unique session peer ID and verified isHost status
      const sseUrl = `/api/signaling?roomId=${encodeURIComponent(id)}&peerId=${encodeURIComponent(myPeerId)}&username=${encodeURIComponent(displayName)}&isHost=${determinedIsHost}`;
      console.log(`[WEBRTC] connecting to signaling server as peerId=${myPeerId} (isHost=${determinedIsHost})`);
      const es = new EventSource(sseUrl);
      eventSourceRef.current = es;

      es.onmessage = async (event) => {
        try {
          const msg: SignalMessage = JSON.parse(event.data);
          await handleSignalMessage(msg, id);
        } catch (err) {
          console.error('Error handling SSE message:', err);
        }
      };

      es.onerror = (err) => {
        console.error('Signaling SSE Connection Error:', err);
      };

      setCallingState('JOINED');
    } catch (error) {
      console.error('Failed to join WebRTC room:', error);
      setCallingState('IDLE');
    }
  };

  const handleSignalMessage = async (msg: SignalMessage, currentRoomId: string) => {
    const { type, senderId, senderName, targetId, offer, answer, candidate, peers, isMicMuted: peerMicMuted, isCamOff: peerCamOff } = msg;
    const myPeerId = sessionPeerIdRef.current;

    // Ignore our own messages (using session peer ID and user id)
    if (
      senderId === myPeerId ||
      msg.hostActionEvent?.byPeerId === myPeerId ||
      (user.id && (senderId === user.id || msg.hostActionEvent?.byHostId === user.id))
    ) {
      return;
    }

    switch (type) {
      case 'existing-peers':
        if (peers) {
          for (const peer of peers) {
            if (peer.peerId !== myPeerId) {
              if (peer.isHost !== undefined) {
                peerIsHostMapRef.current.set(peer.peerId, peer.isHost);
              }
              console.log(`[WEBRTC] existing peer found: ${peer.peerId} (${peer.username}) isHost=${peer.isHost} — creating offer`);
              const pc = createPeerConnection(peer.peerId, peer.username, currentRoomId, peer.isHost);
              const offerInit = await pc.createOffer();
              await pc.setLocalDescription(offerInit);
              console.log(`[WEBRTC] offer created for ${peer.peerId}`);
              sendSignal({
                type: 'offer',
                roomId: currentRoomId,
                senderId: myPeerId,
                senderName: user.username,
                targetId: peer.peerId,
                offer: offerInit,
                isHost: isHostRef.current,
              });
            }
          }
        }
        break;

      case 'peer-joined':
        if (senderId && senderId !== myPeerId) {
          console.log(`[WEBRTC] peer joined: ${senderId} (${senderName}) isHost=${msg.isHost} — preparing peer connection`);
          if (msg.isHost !== undefined) {
            peerIsHostMapRef.current.set(senderId, msg.isHost);
          }
          createPeerConnection(senderId, senderName || 'Guest', currentRoomId, msg.isHost);
        }
        break;

      case 'peer-left':
        if (senderId) {
          console.log(`[WEBRTC] participant disconnected: ${senderId}`);
          removePeer(senderId);
        }
        break;

      case 'offer':
        if (senderId && offer && (targetId === myPeerId || !targetId)) {
          console.log(`[WEBRTC] offer received from ${senderId} — creating answer`);
          if (msg.isHost !== undefined) {
            peerIsHostMapRef.current.set(senderId, msg.isHost);
          }
          const pc = createPeerConnection(senderId, senderName || 'Guest', currentRoomId, msg.isHost);
          await pc.setRemoteDescription(new RTCSessionDescription(offer));
          // Drain any buffered ICE candidates now that remote description is set
          await drainIceCandidateBuffer(pc, senderId);
          const answerInit = await pc.createAnswer();
          await pc.setLocalDescription(answerInit);
          console.log(`[WEBRTC] answer created for ${senderId}`);
          sendSignal({
            type: 'answer',
            roomId: currentRoomId,
            senderId: myPeerId,
            senderName: user.username,
            targetId: senderId,
            answer: answerInit,
            isHost: isHostRef.current,
          });
        }
        break;

      case 'answer':
        if (senderId && answer) {
          console.log(`[WEBRTC] answer received from ${senderId}`);
          const pc = peerConnectionsRef.current.get(senderId);
          if (pc && pc.signalingState !== 'stable') {
            await pc.setRemoteDescription(new RTCSessionDescription(answer));
            if (msg.isHost !== undefined) {
              peerIsHostMapRef.current.set(senderId, msg.isHost);
              setRemotePeersMap((prev) => {
                const next = new Map(prev);
                const p = next.get(senderId);
                if (p) next.set(senderId, { ...p, isHost: msg.isHost });
                return next;
              });
            }
            // Drain any buffered ICE candidates now that remote description is set
            await drainIceCandidateBuffer(pc, senderId);
          }
        }
        break;

      case 'ice-candidate': {
        const incomingCandidates: any[] = msg.candidates || (candidate ? [candidate] : []);
        if (senderId && incomingCandidates.length > 0) {
          const pc = peerConnectionsRef.current.get(senderId);
          if (pc) {
            if (pc.remoteDescription) {
              for (const cand of incomingCandidates) {
                try {
                  await pc.addIceCandidate(new RTCIceCandidate(cand));
                } catch (e) {
                  console.warn('[WEBRTC] Error adding ICE candidate:', e);
                }
              }
            } else {
              const buffer = iceCandidateBufferRef.current.get(senderId) || [];
              buffer.push(...incomingCandidates);
              iceCandidateBufferRef.current.set(senderId, buffer);
            }
          }
        }
        break;
      }

      case 'mute-status':
        if (senderId) {
          setRemotePeersMap((prev) => {
            const next = new Map(prev);
            const existing = next.get(senderId);
            if (existing) {
              next.set(senderId, {
                ...existing,
                isMicMuted: peerMicMuted !== undefined ? peerMicMuted : existing.isMicMuted,
                isCamOff: peerCamOff !== undefined ? peerCamOff : existing.isCamOff,
              });
            }
            return next;
          });
        }
        break;

      case 'caption':
        if (msg.captionEvent && senderId !== user.id) {
          captionListenersRef.current.forEach((listener) => {
            listener(msg.captionEvent!);
          });
        }
        break;

      case 'chat':
        if (msg.chatEvent && senderId !== myPeerId) {
          setChatMessages((prev) => [...prev, msg.chatEvent!]);
          setUnreadChatCount((prev) => prev + 1);
        }
        break;

      case 'reaction':
        if (msg.reactionEvent && senderId !== myPeerId) {
          setRecentReactions((prev) => [...prev.slice(-25), msg.reactionEvent!]);
        }
        break;

      case 'hand-raise':
        if (msg.handRaiseEvent) {
          const { senderId: rId, isRaised } = msg.handRaiseEvent;
          setRaisedHands((prev) => {
            const next = new Map(prev);
            if (isRaised) next.set(rId, true);
            else next.delete(rId);
            return next;
          });
        }
        break;

      case 'whiteboard':
        if (msg.whiteboardEvent && senderId !== myPeerId) {
          whiteboardListenersRef.current.forEach((listener) => {
            listener(msg.whiteboardEvent!);
          });
        }
        break;

      case 'host-action':
        if (msg.hostActionEvent) {
          const { action, targetUserId } = msg.hostActionEvent;
          if (action === 'mute-all') {
            if (localStreamRef.current) {
              const audioTrack = localStreamRef.current.getAudioTracks()[0];
              if (audioTrack && audioTrack.enabled) {
                audioTrack.enabled = false;
                setIsMicMuted(true);
              }
            }
          } else if (action === 'mute-user' && targetUserId === myPeerId) {
            if (localStreamRef.current) {
              const audioTrack = localStreamRef.current.getAudioTracks()[0];
              if (audioTrack && audioTrack.enabled) {
                audioTrack.enabled = false;
                setIsMicMuted(true);
              }
            }
          } else if (action === 'kick-user' && targetUserId === myPeerId) {
            setKickedNotice('You have been removed from the meeting by the host.');
            leaveRoom();
          } else if (action === 'end-meeting') {
            const isSelf =
              msg.hostActionEvent?.byPeerId === myPeerId ||
              senderId === myPeerId ||
              (user.id && (msg.hostActionEvent?.byHostId === user.id || senderId === user.id));
            if (!isSelf) {
              setKickedNotice('The meeting has been ended by the host.');
              leaveRoom();
            }
          }
        }
        break;

      case 'meeting-ended': {
        const isSelf =
          msg.hostActionEvent?.byPeerId === myPeerId ||
          senderId === myPeerId ||
          (user.id && (msg.hostActionEvent?.byHostId === user.id || senderId === user.id));
        if (!isSelf) {
          setKickedNotice('The meeting has been ended by the host.');
          leaveRoom();
        }
        break;
      }

      case 'pin-tile':
        if (msg.pinTileEvent) {
          setPinnedSpeakerId(msg.pinTileEvent.pinnedUserId);
        }
        break;

      case 'poll-create':
        if (msg.pollCreateEvent) {
          setPolls((prev) => [msg.pollCreateEvent!.poll, ...prev]);
        }
        break;

      case 'poll-vote':
        if (msg.pollVoteEvent) {
          const { pollId, optionId, userId } = msg.pollVoteEvent;
          setPolls((prev) =>
            prev.map((poll) => {
              if (poll.id !== pollId) return poll;
              if (poll.votedUserIds.includes(userId)) return poll;
              return {
                ...poll,
                totalVotes: poll.totalVotes + 1,
                votedUserIds: [...poll.votedUserIds, userId],
                options: poll.options.map((opt) =>
                  opt.id === optionId ? { ...opt, votes: opt.votes + 1 } : opt
                ),
              };
            })
          );
        }
        break;

      case 'poll-end':
        if (msg.pollEndEvent) {
          const { pollId } = msg.pollEndEvent;
          setPolls((prev) =>
            prev.map((poll) => (poll.id === pollId ? { ...poll, isActive: false } : poll))
          );
        }
        break;
    }
  };

  const onCaptionEvent = useCallback((listener: CaptionEventListener) => {
    captionListenersRef.current.add(listener);
    return () => {
      captionListenersRef.current.delete(listener);
    };
  }, []);

  const toggleMicrophone = () => {
    if (localStreamRef.current) {
      const audioTrack = localStreamRef.current.getAudioTracks()[0];
      if (audioTrack) {
        audioTrack.enabled = !audioTrack.enabled;
        const newMutedState = !audioTrack.enabled;
        setIsMicMuted(newMutedState);

        if (roomId && sessionPeerIdRef.current) {
          sendSignal({
            type: 'mute-status',
            roomId,
            senderId: sessionPeerIdRef.current,
            isMicMuted: newMutedState,
          });
        }
      }
    }
  };

  const toggleCamera = () => {
    if (localStreamRef.current) {
      const videoTrack = localStreamRef.current.getVideoTracks()[0];
      if (videoTrack) {
        videoTrack.enabled = !videoTrack.enabled;
        const newCamState = !videoTrack.enabled;
        setIsCamOff(newCamState);

        if (roomId && sessionPeerIdRef.current) {
          sendSignal({
            type: 'mute-status',
            roomId,
            senderId: sessionPeerIdRef.current,
            isCamOff: newCamState,
          });
        }
      }
    }
  };

  const toggleScreenShare = async () => {
    if (isScreenSharing) {
      // Revert to camera video track
      if (cameraVideoTrackRef.current && localStreamRef.current) {
        const currentTrack = localStreamRef.current.getVideoTracks()[0];
        if (currentTrack) {
          localStreamRef.current.removeTrack(currentTrack);
          currentTrack.stop();
        }
        localStreamRef.current.addTrack(cameraVideoTrackRef.current);

        // Replace track in peer connections
        peerConnectionsRef.current.forEach((pc) => {
          const sender = pc.getSenders().find((s) => s.track?.kind === 'video');
          if (sender && cameraVideoTrackRef.current) {
            sender.replaceTrack(cameraVideoTrackRef.current);
          }
        });
      }
      setIsScreenSharing(false);
    } else {
      try {
        const screenStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
        const screenTrack = screenStream.getVideoTracks()[0];
        screenTrackRef.current = screenTrack;

        if (localStreamRef.current) {
          const currentTrack = localStreamRef.current.getVideoTracks()[0];
          if (currentTrack) {
            localStreamRef.current.removeTrack(currentTrack);
          }
          localStreamRef.current.addTrack(screenTrack);
        }

        // Replace video sender track for all remote peers
        peerConnectionsRef.current.forEach((pc) => {
          const sender = pc.getSenders().find((s) => s.track?.kind === 'video');
          if (sender) {
            sender.replaceTrack(screenTrack);
          }
        });

        screenTrack.onended = () => {
          toggleScreenShare();
        };

        setIsScreenSharing(true);
      } catch (err) {
        console.error('Error starting screen share:', err);
      }
    }
  };

  const isHandRaised = !!raisedHands.get(sessionPeerIdRef.current);

  const toggleHandRaise = async () => {
    const myPeerId = sessionPeerIdRef.current;
    const nextState = !isHandRaised;
    setRaisedHands((prev) => {
      const next = new Map(prev);
      if (nextState) next.set(myPeerId, true);
      else next.delete(myPeerId);
      return next;
    });

    if (roomId && myPeerId) {
      await sendSignal({
        type: 'hand-raise',
        roomId,
        senderId: myPeerId,
        senderName: user.username,
        handRaiseEvent: {
          senderId: myPeerId,
          senderName: user.username,
          isRaised: nextState,
        },
      });
    }
  };

  const sendChatMessage = async (text: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!text.trim() || !roomId || !myPeerId) return;
    const msgItem: ChatMessage = {
      id: `${myPeerId}-${Date.now()}`,
      senderId: myPeerId,
      senderName: user.username,
      text: text.trim(),
      timestamp: Date.now(),
    };
    setChatMessages((prev) => [...prev, msgItem]);

    // Record chat message in DB
    fetch(`/api/meetings/${encodeURIComponent(roomId)}/record`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        type: 'message',
        senderId: myPeerId,
        senderName: user.username,
        text: text.trim(),
        timestamp: Date.now(),
      }),
    }).catch(() => {});

    await sendSignal({
      type: 'chat',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      chatEvent: msgItem,
    });
  };

  const resetUnreadChatCount = () => {
    setUnreadChatCount(0);
  };

  const sendReaction = async (emoji: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    const reactionItem: FloatingReaction = {
      id: `${myPeerId}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      senderId: myPeerId,
      senderName: user.username,
      emoji,
      timestamp: Date.now(),
    };
    setRecentReactions((prev) => [...prev.slice(-25), reactionItem]);

    await sendSignal({
      type: 'reaction',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      reactionEvent: reactionItem,
    });
  };

  const sendWhiteboardDraw = async (draw: WhiteboardDrawEvent) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    await sendSignal({
      type: 'whiteboard',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      whiteboardEvent: draw,
    });
  };

  const onWhiteboardEvent = useCallback((listener: WhiteboardEventListener) => {
    whiteboardListenersRef.current.add(listener);
    return () => {
      whiteboardListenersRef.current.delete(listener);
    };
  }, []);

  const muteParticipant = async (targetUserId: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    await sendSignal({
      type: 'host-action',
      roomId,
      senderId: myPeerId,
      targetId: targetUserId,
      hostActionEvent: {
        action: 'mute-user',
        targetUserId,
        byHostId: myPeerId,
        byHostName: user.username,
      },
    });
  };

  const muteAllParticipants = async () => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    await sendSignal({
      type: 'host-action',
      roomId,
      senderId: myPeerId,
      hostActionEvent: {
        action: 'mute-all',
        byHostId: myPeerId,
        byHostName: user.username,
      },
    });
  };

  const kickParticipant = async (targetUserId: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    await sendSignal({
      type: 'host-action',
      roomId,
      senderId: myPeerId,
      targetId: targetUserId,
      hostActionEvent: {
        action: 'kick-user',
        targetUserId,
        byHostId: myPeerId,
        byHostName: user.username,
      },
    });
    removePeer(targetUserId);
  };

  const createPoll = async (question: string, optionTexts: string[]) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId || !question.trim()) return;
    const newPoll: PollData = {
      id: `poll-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      question: question.trim(),
      options: optionTexts
        .filter((t) => t.trim().length > 0)
        .map((text, i) => ({ id: `opt-${i}`, text: text.trim(), votes: 0 })),
      creatorId: myPeerId,
      creatorName: user.username || 'Host',
      isActive: true,
      totalVotes: 0,
      votedUserIds: [],
    };
    setPolls((prev) => [newPoll, ...prev]);

    await sendSignal({
      type: 'poll-create',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      pollCreateEvent: { poll: newPoll },
    });
  };

  const votePoll = async (pollId: string, optionId: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    setPolls((prev) =>
      prev.map((poll) => {
        if (poll.id !== pollId) return poll;
        if (poll.votedUserIds.includes(myPeerId)) return poll;
        return {
          ...poll,
          totalVotes: poll.totalVotes + 1,
          votedUserIds: [...poll.votedUserIds, myPeerId],
          options: poll.options.map((opt) =>
            opt.id === optionId ? { ...opt, votes: opt.votes + 1 } : opt
          ),
        };
      })
    );

    await sendSignal({
      type: 'poll-vote',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      pollVoteEvent: { pollId, optionId, userId: myPeerId },
    });
  };

  const endPoll = async (pollId: string) => {
    const myPeerId = sessionPeerIdRef.current;
    if (!roomId || !myPeerId) return;
    setPolls((prev) =>
      prev.map((poll) => (poll.id === pollId ? { ...poll, isActive: false } : poll))
    );

    await sendSignal({
      type: 'poll-end',
      roomId,
      senderId: myPeerId,
      senderName: user.username,
      pollEndEvent: { pollId },
    });
  };

  const leaveRoom = () => {
    console.log('[WEBRTC] stopping stream and leaving room');
    const currentRoomId = roomId;

    if (currentRoomId) {
      fetch(`/api/meetings/${encodeURIComponent(currentRoomId)}/record`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: 'participant-leave',
          userId: user.id || sessionPeerIdRef.current,
        }),
      }).catch(() => {});
    }

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }

    peerConnectionsRef.current.forEach((pc) => pc.close());
    peerConnectionsRef.current.clear();
    iceCandidateBufferRef.current.clear();

    // Stop canvas animation/interval if running
    if (canvasIntervalRef.current !== null) {
      clearInterval(canvasIntervalRef.current);
      canvasIntervalRef.current = null;
    }
    if (canvasAnimFrameRef.current !== null) {
      cancelAnimationFrame(canvasAnimFrameRef.current);
      canvasAnimFrameRef.current = null;
    }
    canvasStreamRef.current = null;

    if (localStreamRef.current) {
      console.log('[WEBRTC] stopping stream tracks');
      localStreamRef.current.getTracks().forEach((track) => track.stop());
    }

    setLocalStream(null);
    setRemotePeersMap(new Map());
    setCallingState('LEFT');
    setRoomId(null);
    setPinnedSpeakerId(null);
    setRaisedHands(new Map());
    setPolls([]);
    setIsHost(false);
    isHostRef.current = false;
    setHostId(null);
    hostIdRef.current = null;
    peerIsHostMapRef.current.clear();

    // Clean up audio graph
    detachAudioStream(sessionPeerIdRef.current || 'local');
    audioAnalysersRef.current.forEach(({ source }) => {
      try {
        source.disconnect();
      } catch {}
    });
    audioAnalysersRef.current.clear();
    if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
  };

  const endMeeting = async (): Promise<{ success: boolean; meetingId?: string; summary?: any; error?: string }> => {
    if (!roomId) return { success: false, error: 'No active meeting' };
    const currentRoomId = roomId;

    try {
      const token = typeof window !== 'undefined' ? localStorage.getItem('auth_token') || '' : '';
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };
      if (token) {
        headers['Authorization'] = `Bearer ${token}`;
      }
      headers['x-guest-id'] = user.id || sessionPeerIdRef.current;
      headers['x-session-peer-id'] = sessionPeerIdRef.current;

      const res = await fetch(`/api/meetings/${encodeURIComponent(currentRoomId)}/end`, {
        method: 'POST',
        headers,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to end meeting');
      }

      leaveRoom();
      return { success: true, meetingId: currentRoomId, summary: data.summary };
    } catch (err: any) {
      console.error('[WebRTC] endMeeting error:', err);
      return { success: false, error: err?.message || 'Failed to end meeting' };
    }
  };

  const remotePeersList = useMemo(() => Array.from(remotePeersMap.values()), [remotePeersMap]);
  const participantsCount = remotePeersList.length + 1;
  const mySessionPeerId = sessionPeerIdRef.current;

  return (
    <WebRTCContext.Provider
      value={{
        roomId,
        callingState,
        localStream,
        remotePeers: remotePeersList,
        isMicMuted,
        isCamOff,
        isScreenSharing,
        activeSpeakerId: activeSpeakerId === mySessionPeerId ? mySessionPeerId : activeSpeakerId,
        pinnedSpeakerId,
        setPinnedSpeakerId,
        toggleMicrophone,
        toggleCamera,
        toggleScreenShare,
        joinRoom,
        leaveRoom,
        isHost,
        hostId,
        endMeeting,
        participantsCount,
        localPeerId: mySessionPeerId,
        onCaptionEvent,
        raisedHands,
        isHandRaised,
        toggleHandRaise,
        chatMessages,
        sendChatMessage,
        unreadChatCount,
        resetUnreadChatCount,
        recentReactions,
        sendReaction,
        sendWhiteboardDraw,
        onWhiteboardEvent,
        muteParticipant,
        muteAllParticipants,
        kickParticipant,
        kickedNotice,
        polls,
        createPoll,
        votePoll,
        endPoll,
      }}
    >
      {children}
    </WebRTCContext.Provider>
  );
};

export const useWebRTC = () => {
  const context = useContext(WebRTCContext);
  if (!context) {
    throw new Error('useWebRTC must be used within a WebRTCProvider');
  }
  return context;
};
