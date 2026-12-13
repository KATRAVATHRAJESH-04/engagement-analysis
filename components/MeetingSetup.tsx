'use client';

import { useEffect, useRef, useState } from 'react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';
import { Button } from './ui/button';
import { VideoOff, Volume2, Mic, CheckCircle2, Camera, Loader2, Shield } from 'lucide-react';
import { cn } from '@/lib/utils';
import { getMeetingById } from '@/lib/meeting-store';

// Helper: create a high quality synthetic virtual camera stream for multi-browser testing on one machine
const createSyntheticCameraStream = (
  label: string,
  subtitle = 'Virtual Camera (Physical in use)'
): { stream: MediaStream; stop: () => void } => {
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
    ctx.fillText(subtitle, 320, 325);

    // Live frame / timestamp — guarantees viewer sees continuous motion
    ctx.font = '12px monospace';
    ctx.fillStyle = '#94a3b8';
    const timeStr = new Date().toLocaleTimeString();
    ctx.fillText(`LIVE STREAM • ${timeStr}`, 320, 360);
  };

  draw();
  const intervalId = setInterval(draw, 1000 / 20); // 20 fps constant stream
  const stream = canvas.captureStream(20);
  (stream as any).isSynthetic = true;
  stream.getVideoTracks().forEach((t) => {
    (t as any).isSynthetic = true;
  });

  return {
    stream,
    stop: () => clearInterval(intervalId),
  };
};

const MeetingSetup = ({
  setIsSetupComplete,
}: {
  setIsSetupComplete: (value: boolean) => void;
}) => {
  const { user } = useGuestUser();
  const { joinRoom, toggleMicrophone, toggleCamera, isMicMuted, isCamOff } = useWebRTC();
  const [isMicCamToggled, setIsMicCamToggled] = useState(false);
  const [previewStream, setPreviewStream] = useState<MediaStream | null>(null);
  const [isUsingVirtualCamera, setIsUsingVirtualCamera] = useState(false);
  const [micVolume, setMicVolume] = useState(0);
  const [isTestingSpeaker, setIsTestingSpeaker] = useState(false);
  const [isJoining, setIsJoining] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const isJoiningRef = useRef(false);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let syntheticCleanup: (() => void) | null = null;
    const displayName = user?.username || 'You';

    async function startPreview() {
      let activeStream: MediaStream | null = null;
      try {
        activeStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
        setIsUsingVirtualCamera(false);
      } catch (err: any) {
        console.warn('Physical camera unavailable (may be in use by another tab or app):', err);
        setIsUsingVirtualCamera(true);

        // Try getting real microphone audio alone so mic visualizer and voice still work!
        let audioStream: MediaStream | null = null;
        try {
          audioStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
        } catch (audioErr) {
          console.warn('Microphone also unavailable:', audioErr);
        }

        // Generate synthetic video track so participant still publishes video to peers
        const synthetic = createSyntheticCameraStream(displayName, 'Virtual Camera (Physical camera in use)');
        syntheticCleanup = synthetic.stop;

        const audioTracks = audioStream ? audioStream.getAudioTracks() : [];
        activeStream = new MediaStream([
          ...audioTracks,
          ...synthetic.stream.getVideoTracks(),
        ]);
      }

      stream = activeStream;
      setPreviewStream(activeStream);
      if (videoRef.current && activeStream) {
        videoRef.current.srcObject = activeStream;
      }

      // Setup audio visualizer
      if (activeStream) {
        const audioTracks = activeStream.getAudioTracks();
        if (audioTracks.length > 0) {
          const AudioContextClass =
            window.AudioContext ||
            (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
          if (AudioContextClass) {
            const ctx = new AudioContextClass();
            audioContextRef.current = ctx;
            const source = ctx.createMediaStreamSource(activeStream);
            const analyser = ctx.createAnalyser();
            analyser.fftSize = 64;
            analyser.smoothingTimeConstant = 0.8;
            source.connect(analyser);

            const dataArray = new Uint8Array(analyser.frequencyBinCount);
            const updateMeter = () => {
              analyser.getByteFrequencyData(dataArray);
              let sum = 0;
              for (let i = 0; i < dataArray.length; i++) {
                sum += dataArray[i];
              }
              const avg = sum / dataArray.length;
              // Map 0-128 to 0-100%
              const level = Math.min(100, Math.round((avg / 90) * 100));
              setMicVolume(level);
              animFrameRef.current = requestAnimationFrame(updateMeter);
            };
            updateMeter();
          }
        }
      }
    }

    startPreview();

    return () => {
      if (syntheticCleanup) syntheticCleanup();
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close().catch(() => {});
      }
      if (stream && !isJoiningRef.current) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, [user?.username]);

  const testSpeakerChime = () => {
    try {
      setIsTestingSpeaker(true);
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const now = ctx.currentTime;

      // Clean two-tone chime (C5 = 523Hz, G5 = 784Hz)
      const osc1 = ctx.createOscillator();
      const gain1 = ctx.createGain();
      osc1.frequency.setValueAtTime(523.25, now);
      gain1.gain.setValueAtTime(0.2, now);
      gain1.gain.exponentialRampToValueAtTime(0.001, now + 0.5);
      osc1.connect(gain1);
      gain1.connect(ctx.destination);
      osc1.start(now);
      osc1.stop(now + 0.5);

      const osc2 = ctx.createOscillator();
      const gain2 = ctx.createGain();
      osc2.frequency.setValueAtTime(783.99, now + 0.2);
      gain2.gain.setValueAtTime(0.25, now + 0.2);
      gain2.gain.exponentialRampToValueAtTime(0.001, now + 0.8);
      osc2.connect(gain2);
      gain2.connect(ctx.destination);
      osc2.start(now + 0.2);
      osc2.stop(now + 0.8);

      setTimeout(() => {
        setIsTestingSpeaker(false);
        ctx.close().catch(() => {});
      }, 1000);
    } catch (e) {
      console.warn('Speaker test failed:', e);
      setIsTestingSpeaker(false);
    }
  };

  const handleJoin = async () => {
    if (isJoining) return;
    setIsJoining(true);
    try {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close().catch(() => {});
      }

      // Mark joining so cleanup doesn't kill the stream
      isJoiningRef.current = true;

      if (isMicCamToggled) {
        if (!isMicMuted) toggleMicrophone();
        if (!isCamOff) toggleCamera();
      }

      const roomId = window.location.pathname.split('/').pop() || 'default-room';
      await joinRoom(roomId, previewStream || undefined);
      setIsSetupComplete(true);
    } catch (err) {
      console.error('Failed to join room:', err);
      setIsJoining(false);
    }
  };

  return (
    <div className="flex min-h-screen w-full flex-col items-center justify-center gap-6 text-white bg-dark-1 px-4 py-8">
      <div className="text-center flex flex-col items-center">
        <h1 className="text-3xl font-bold tracking-tight">Green Room & Setup</h1>
        <p className="text-sm text-sky-1 mt-1">Configure audio, camera diagnostics, and multilingual AI translation</p>
        {(() => {
          const roomId = typeof window !== 'undefined' ? window.location.pathname.split('/').pop() || '' : '';
          const isPersonal = typeof window !== 'undefined' && (
            window.location.search.includes('personal=true') ||
            (user?.id && roomId === user.id)
          );
          const stored = getMeetingById(roomId);
          const isLikelyHost = Boolean(
            (isPersonal && (user?.id ? roomId === user.id : true)) ||
            (user?.id && stored?.createdById === user.id)
          );
          return (
            <div className="mt-2.5">
              {isLikelyHost ? (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-600/20 px-3 py-1 text-xs font-semibold text-blue-300 border border-blue-500/40 shadow-sm">
                  <Shield size={12} className="fill-blue-400" />
                  <span>Entering as Host</span>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-800/80 px-3 py-1 text-xs font-medium text-slate-300 border border-slate-700/60 shadow-sm">
                  <span>Entering as Participant</span>
                </span>
              )}
            </div>
          );
        })()}
      </div>

      {/* Video Preview Box */}
      <div className="relative flex h-[280px] w-full max-w-[480px] items-center justify-center overflow-hidden rounded-2xl bg-dark-3 border border-dark-4 shadow-2xl">
        {previewStream && !isMicCamToggled ? (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={cn(
                'h-full w-full object-cover',
                isUsingVirtualCamera ? 'scale-x-100' : 'scale-x-[-1]'
              )}
            />
            <span
              className={cn(
                'absolute top-3 left-3 z-10 flex items-center gap-1.5 px-2.5 py-1 rounded-full text-white text-[11px] font-semibold backdrop-blur-md shadow-md',
                isUsingVirtualCamera ? 'bg-amber-500/90' : 'bg-emerald-600/90'
              )}
            >
              {isUsingVirtualCamera ? <Camera size={12} /> : <CheckCircle2 size={12} />}
              <span>{isUsingVirtualCamera ? 'Virtual Camera' : 'Live Camera'}</span>
            </span>
          </>
        ) : (
          <div className="flex flex-col items-center justify-center gap-2 text-gray-400">
            <VideoOff size={48} />
            <span className="text-sm font-medium">Camera is Off</span>
          </div>
        )}
      </div>

      {/* Camera busy notification banner */}
      {isUsingVirtualCamera && (
        <div className="flex items-start gap-2.5 max-w-[480px] w-full rounded-xl bg-amber-500/15 border border-amber-500/30 p-3 text-xs text-amber-200 shadow-lg">
          <Camera size={16} className="text-amber-400 shrink-0 mt-0.5" />
          <div className="flex flex-col gap-0.5">
            <span className="font-semibold text-amber-300">Physical camera is in use by another browser/tab</span>
            <span className="text-amber-200/90 text-[11px] leading-relaxed">
              Virtual Camera is active for this participant so you can test multi-participant video on the same machine without black screens.
            </span>
          </div>
        </div>
      )}

      {/* Audio Diagnostics: Mic Level & Speaker Test */}
      <div className="w-full max-w-[480px] rounded-xl border border-dark-3 bg-dark-2/90 p-4 shadow-lg flex flex-col gap-3">
        <div className="flex items-center justify-between border-b border-dark-3 pb-2">
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-green-400">
            <Mic size={15} />
            <span>Audio Diagnostics</span>
          </div>
          <button
            onClick={testSpeakerChime}
            disabled={isTestingSpeaker}
            className="flex items-center gap-1 text-xs font-medium px-2.5 py-1 rounded-lg bg-dark-3 hover:bg-dark-4 text-slate-200 border border-dark-4 transition-all"
          >
            <Volume2 size={13} className={isTestingSpeaker ? 'text-blue-400 animate-bounce' : 'text-slate-400'} />
            <span>{isTestingSpeaker ? 'Playing Chime…' : 'Test Speaker'}</span>
          </button>
        </div>

        {/* Live Mic Volume Level Meter */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Microphone Input Level</span>
            <span className="font-mono text-[11px] text-slate-300">{micVolume > 5 ? `${micVolume}%` : 'Idle'}</span>
          </div>
          <div className="h-2.5 w-full bg-dark-3 rounded-full overflow-hidden p-0.5 border border-dark-4">
            <div
              className="h-full rounded-full transition-all duration-75 bg-gradient-to-r from-emerald-500 via-amber-400 to-red-500"
              style={{ width: `${isMicCamToggled ? 0 : micVolume}%` }}
            />
          </div>
          <p className="text-[11px] text-slate-500">
            {isMicCamToggled
              ? 'Mic is turned off for entry.'
              : micVolume > 10
              ? '✅ Microphone is capturing audio clearly.'
              : 'Speak to test your microphone levels.'}
          </p>
        </div>
      </div>

      <div className="flex items-center justify-center gap-4">
        <label className="flex items-center justify-center gap-2 font-medium cursor-pointer text-sky-1 hover:text-white text-sm">
          <input
            type="checkbox"
            checked={isMicCamToggled}
            onChange={(e) => setIsMicCamToggled(e.target.checked)}
            className="h-4 w-4 rounded border-gray-600 bg-dark-3 text-blue-600 focus:ring-blue-500"
          />
          Join with mic and camera off
        </label>
      </div>

      <Button
        id="join-meeting-btn"
        disabled={isJoining}
        className="rounded-xl bg-blue-1 px-8 py-3 font-semibold text-white transition-all hover:bg-blue-600 hover:scale-105 shadow-lg shadow-blue-500/20 disabled:opacity-60"
        onClick={handleJoin}
      >
        {isJoining ? (
          <span className="flex items-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin" />
            Joining Meeting...
          </span>
        ) : (
          'Join Meeting'
        )}
      </Button>
    </div>
  );
};

export default MeetingSetup;

