'use client';

import React, { useState } from 'react';
import { Mic, MicOff, Video, VideoOff, ScreenShare, PhoneOff, Smile } from 'lucide-react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { cn } from '@/lib/utils';
import { ReactionPicker } from './ReactionsOverlay';

interface CallControlsProps {
  onLeave: () => void;
  isHost?: boolean;
  onEndMeeting?: () => void;
}

const CallControls: React.FC<CallControlsProps> = ({ onLeave, isHost = false, onEndMeeting }) => {
  const {
    isMicMuted,
    isCamOff,
    isScreenSharing,
    toggleMicrophone,
    toggleCamera,
    toggleScreenShare,
    leaveRoom,
    isHandRaised,
    toggleHandRaise,
  } = useWebRTC();

  const [showReactions, setShowReactions] = useState(false);

  const handleLeave = () => {
    leaveRoom();
    onLeave();
  };

  return (
    <div className="relative flex items-center justify-center gap-2 sm:gap-3">
      {/* Reactions Floating Popup Picker */}
      {showReactions && (
        <div className="absolute -top-14 left-1/2 -translate-x-1/2 z-50 animate-in fade-in zoom-in-90 duration-150">
          <ReactionPicker onSelect={() => setShowReactions(false)} />
        </div>
      )}

      {/* Microphone Control */}
      <button
        onClick={toggleMicrophone}
        className={cn(
          'flex h-11 w-11 cursor-pointer items-center justify-center rounded-2xl transition-all duration-200 hover:scale-105',
          isMicMuted ? 'bg-red-600 hover:bg-red-700' : 'bg-[#19232d] hover:bg-[#4c535b]'
        )}
        title={isMicMuted ? 'Unmute Microphone' : 'Mute Microphone'}
      >
        {isMicMuted ? <MicOff size={20} className="text-white" /> : <Mic size={20} className="text-white" />}
      </button>

      {/* Camera Control */}
      <button
        onClick={toggleCamera}
        className={cn(
          'flex h-11 w-11 cursor-pointer items-center justify-center rounded-2xl transition-all duration-200 hover:scale-105',
          isCamOff ? 'bg-red-600 hover:bg-red-700' : 'bg-[#19232d] hover:bg-[#4c535b]'
        )}
        title={isCamOff ? 'Turn Camera On' : 'Turn Camera Off'}
      >
        {isCamOff ? <VideoOff size={20} className="text-white" /> : <Video size={20} className="text-white" />}
      </button>

      {/* Screen Share Control */}
      <button
        onClick={toggleScreenShare}
        className={cn(
          'flex h-11 w-11 cursor-pointer items-center justify-center rounded-2xl transition-all duration-200 hover:scale-105',
          isScreenSharing ? 'bg-blue-600 hover:bg-blue-700' : 'bg-[#19232d] hover:bg-[#4c535b]'
        )}
        title={isScreenSharing ? 'Stop Screen Share' : 'Share Screen'}
      >
        <ScreenShare size={20} className="text-white" />
      </button>

      {/* ✋ Hand Raise Button */}
      <button
        onClick={toggleHandRaise}
        className={cn(
          'flex h-11 cursor-pointer items-center justify-center gap-1.5 rounded-2xl px-3 transition-all duration-200 hover:scale-105',
          isHandRaised
            ? 'bg-amber-500 text-slate-900 shadow-amber-500/20 shadow-md font-bold'
            : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
        )}
        title={isHandRaised ? 'Lower Hand' : 'Raise Hand'}
      >
        <span className="text-base select-none">✋</span>
        <span className="text-xs font-semibold hidden md:inline">
          {isHandRaised ? 'Lower' : 'Raise'}
        </span>
      </button>

      {/* Emoji Reactions Trigger Button */}
      <button
        onClick={() => setShowReactions((prev) => !prev)}
        className={cn(
          'flex h-11 w-11 cursor-pointer items-center justify-center rounded-2xl transition-all duration-200 hover:scale-105',
          showReactions ? 'bg-yellow-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
        )}
        title="Send an emoji reaction"
      >
        <Smile size={20} />
      </button>

      {/* Leave / End Meeting Button */}
      {isHost ? (
        <button
          onClick={onEndMeeting}
          className="flex h-11 cursor-pointer items-center justify-center gap-2 rounded-2xl bg-red-600 px-4 text-xs font-semibold text-white transition-all duration-200 hover:bg-red-700 hover:scale-105 shadow-lg shadow-red-600/20"
          title="End Meeting"
        >
          <PhoneOff size={16} />
          <span className="hidden sm:inline">End Meeting</span>
        </button>
      ) : (
        <button
          onClick={handleLeave}
          className="flex h-11 cursor-pointer items-center justify-center gap-2 rounded-2xl bg-red-600 px-4 text-xs font-semibold text-white transition-all duration-200 hover:bg-red-700 hover:scale-105"
          title="Leave Meeting"
        >
          <PhoneOff size={16} />
          <span className="hidden sm:inline">Leave Call</span>
        </button>
      )}
    </div>
  );
};

export default CallControls;
