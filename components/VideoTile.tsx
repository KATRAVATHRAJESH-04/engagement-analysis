'use client';

import React, { useEffect, useRef, useState } from 'react';
import { MicOff, User, Pin, PinOff, ExternalLink, Sparkles, Shield } from 'lucide-react';
import { cn } from '@/lib/utils';

interface VideoTileProps {
  stream: MediaStream | null;
  username: string;
  isMicMuted?: boolean;
  isCamOff?: boolean;
  isSpeaking?: boolean;
  isLocal?: boolean;
  isHandRaised?: boolean;
  isPinned?: boolean;
  isHost?: boolean;
  onTogglePin?: () => void;
  className?: string;
  engagementScore?: number | null;
  engagementLevel?: string | null;
  engagementStatus?: string | null;
}

const VideoTileComponent: React.FC<VideoTileProps> = ({
  stream,
  username,
  isMicMuted = false,
  isCamOff = false,
  isSpeaking = false,
  isLocal = false,
  isHandRaised = false,
  isPinned = false,
  isHost = false,
  onTogglePin,
  className,
  engagementScore,
  engagementLevel,
  engagementStatus,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [isHovered, setIsHovered] = useState(false);

  const isSynthetic = Boolean(
    stream &&
      ((stream as any).isSynthetic ||
        stream.getVideoTracks().some((t) => (t as any).isSynthetic))
  );
  const [isMirrored, setIsMirrored] = useState(isLocal && !isSynthetic);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (stream && video.srcObject !== stream) {
      video.srcObject = stream;
      video.play().catch(() => {});
    } else if (!stream && video.srcObject) {
      video.srcObject = null;
    }
  }, [stream]);

  const hasVideoTrack =
    stream && stream.getVideoTracks().length > 0 && stream.getVideoTracks()[0].enabled;

  const handleTogglePiP = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!videoRef.current) return;
    try {
      if (document.pictureInPictureElement) {
        await document.exitPictureInPicture();
      } else if (document.pictureInPictureEnabled) {
        await videoRef.current.requestPictureInPicture();
      }
    } catch (err) {
      console.warn('PiP error:', err);
    }
  };

  const showVideo = stream && hasVideoTrack && !isCamOff;

  return (
    <div
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      onClick={onTogglePin}
      className={cn(
        'group relative flex items-center justify-center overflow-hidden rounded-2xl bg-dark-3 transition-all duration-200 border-2 cursor-pointer',
        isSpeaking ? 'border-blue-500 shadow-lg shadow-blue-500/20' : 'border-transparent',
        isPinned && 'ring-2 ring-purple-500 shadow-purple-500/30 shadow-lg',
        className
      )}
      title={isPinned ? 'Click to unpin participant' : 'Click to scale/spotlight participant'}
    >
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted={isLocal}
        className={cn(
          'h-full w-full object-cover',
          isMirrored ? 'scale-x-[-1]' : 'scale-x-100',
          showVideo ? 'block' : 'hidden'
        )}
      />
      {!showVideo && (
        <div className="flex flex-col items-center justify-center gap-3 text-gray-400">
          <div className="flex h-20 w-20 items-center justify-center rounded-full bg-dark-1 text-2xl font-bold text-white shadow-inner">
            {username ? username.charAt(0).toUpperCase() : <User size={36} />}
          </div>
          <span className="text-sm font-medium">{username}</span>
        </div>
      )}

      {/* ✋ Hand Raised Badge (Top-Left) */}
      {isHandRaised && (
        <div className="absolute top-3 left-3 z-20 flex items-center gap-1.5 rounded-full bg-amber-500/95 px-3 py-1 text-xs font-bold text-slate-900 shadow-xl backdrop-blur-sm animate-bounce">
          <span className="text-sm select-none">✋</span>
          <span>Hand Raised</span>
        </div>
      )}

      {/* 📌 Pinned Indicator (Top-Left if not hand-raised) */}
      {isPinned && !isHandRaised && (
        <div className="absolute top-3 left-3 z-20 flex items-center gap-1 rounded-full bg-purple-600/90 px-2.5 py-1 text-xs font-semibold text-white shadow-md backdrop-blur-sm">
          <Pin size={12} fill="white" />
          <span>Pinned</span>
        </div>
      )}

      {/* Hover Action Controls (Top-Right) */}
      <div
        className={cn(
          'absolute top-3 right-3 z-20 flex items-center gap-1.5 transition-opacity duration-200',
          isHovered ? 'opacity-100' : 'opacity-0'
        )}
      >
        {/* Pin/Spotlight Button */}
        {onTogglePin && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              onTogglePin();
            }}
            className={cn(
              'flex h-8 w-8 items-center justify-center rounded-xl backdrop-blur-md transition-colors',
              isPinned
                ? 'bg-purple-600 text-white'
                : 'bg-black/60 text-slate-300 hover:bg-black/80 hover:text-white'
            )}
            title={isPinned ? 'Unpin participant' : 'Pin participant to spotlight'}
          >
            {isPinned ? <PinOff size={14} /> : <Pin size={14} />}
          </button>
        )}

        {/* Picture-in-Picture Button */}
        {hasVideoTrack && !isCamOff && (
          <button
            onClick={handleTogglePiP}
            className="flex h-8 w-8 items-center justify-center rounded-xl bg-black/60 text-slate-300 hover:bg-black/80 hover:text-white backdrop-blur-md transition-colors"
            title="Open in Picture-in-Picture floating window"
          >
            <ExternalLink size={14} />
          </button>
        )}

        {/* Local Mirror Toggle */}
        {isLocal && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              setIsMirrored((prev) => !prev);
            }}
            className="flex h-8 w-8 items-center justify-center rounded-xl bg-black/60 text-slate-300 hover:bg-black/80 hover:text-white backdrop-blur-md transition-colors"
            title="Mirror camera"
          >
            <Sparkles size={14} />
          </button>
        )}
      </div>

      {/* Participant info overlay at bottom-left with distinct Host vs Participant badge */}
      <div className="absolute bottom-3 left-3 z-10 flex items-center gap-2 rounded-lg bg-black/75 px-2.5 py-1.5 backdrop-blur-md border border-white/10 shadow-md">
        <span className="text-xs font-semibold text-white max-w-[130px] truncate">
          {username} {isLocal && '(You)'}
        </span>

        {/* Distinct Host vs Participant Role Pill */}
        {isHost ? (
          <span className="flex items-center gap-1 rounded-md bg-blue-600 px-1.5 py-0.5 text-[10px] font-bold text-white shadow-sm border border-blue-400/40 tracking-wider">
            <Shield size={10} className="fill-white" />
            <span>HOST</span>
          </span>
        ) : (
          <span className="rounded-md bg-slate-700/80 px-1.5 py-0.5 text-[9px] font-medium text-slate-300 border border-slate-600/40 tracking-wider">
            PARTICIPANT
          </span>
        )}

        {isMicMuted && (
          <span className="text-red-500 bg-red-950/80 p-1 rounded-full">
            <MicOff size={12} />
          </span>
        )}
      </div>

      {/* Live Participant Engagement Pill (Bottom-Right) */}
      {engagementScore !== undefined && engagementScore !== null && (engagementStatus === 'LIVE' || engagementStatus === 'low_confidence') && (
        <div className="absolute bottom-3 right-3 z-10 flex items-center gap-1.5 rounded-lg bg-black/60 px-2.5 py-1 backdrop-blur-md text-[11px] font-bold border border-white/10 shadow-sm">
          <span
            className={cn(
              'h-2 w-2 rounded-full',
              engagementLevel === 'Very High'
                ? 'bg-emerald-400'
                : engagementLevel === 'High'
                ? 'bg-cyan-400'
                : engagementLevel === 'Low'
                ? 'bg-amber-400'
                : 'bg-rose-400'
            )}
          />
          <span className="text-white font-mono">{engagementScore}%</span>
        </div>
      )}
      {engagementStatus === 'FACE_NOT_DETECTED' && (
        <div className="absolute bottom-3 right-3 z-10 flex items-center gap-1 rounded-lg bg-black/60 px-2 py-1 backdrop-blur-md text-[10px] text-slate-400 font-medium border border-white/10">
          <span>Face Not Detected</span>
        </div>
      )}
      {engagementStatus === 'PROCESSING' && (
        <div className="absolute bottom-3 right-3 z-10 flex items-center gap-1 rounded-lg bg-black/60 px-2 py-1 backdrop-blur-md text-[10px] text-sky-300 font-medium border border-sky-500/20">
          <span>Analyzing...</span>
        </div>
      )}
      {engagementStatus === 'MODEL_NOT_LOADED' && (
        <div className="absolute bottom-3 right-3 z-10 flex items-center gap-1 rounded-lg bg-black/60 px-2 py-1 backdrop-blur-md text-[10px] text-rose-400 font-medium border border-rose-500/20">
          <span>Model Offline</span>
        </div>
      )}
    </div>
  );
};

export const VideoTile = React.memo(VideoTileComponent, (prev, next) => {
  return (
    prev.stream === next.stream &&
    prev.username === next.username &&
    prev.isMicMuted === next.isMicMuted &&
    prev.isCamOff === next.isCamOff &&
    prev.isSpeaking === next.isSpeaking &&
    prev.isLocal === next.isLocal &&
    prev.isHandRaised === next.isHandRaised &&
    prev.isPinned === next.isPinned &&
    prev.isHost === next.isHost &&
    prev.className === next.className &&
    prev.engagementScore === next.engagementScore &&
    prev.engagementLevel === next.engagementLevel &&
    prev.engagementStatus === next.engagementStatus
  );
});
export default VideoTile;

