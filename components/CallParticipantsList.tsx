'use client';

import React from 'react';
import { X, Mic, MicOff, User, VolumeX, Pin, PinOff, UserMinus, Shield } from 'lucide-react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';
import { cn } from '@/lib/utils';

interface CallParticipantsListProps {
  onClose: () => void;
}

const CallParticipantsList: React.FC<CallParticipantsListProps> = ({ onClose }) => {
  const {
    remotePeers,
    isMicMuted,
    participantsCount,
    raisedHands,
    isHandRaised,
    pinnedSpeakerId,
    setPinnedSpeakerId,
    muteParticipant,
    muteAllParticipants,
    kickParticipant,
    isHost,
  } = useWebRTC();
  const { user } = useGuestUser();

  const handleKick = (peerId: string, peerName: string) => {
    if (window.confirm(`Are you sure you want to remove ${peerName} from the meeting?`)) {
      kickParticipant(peerId);
    }
  };

  return (
    <div className="flex h-full w-[340px] max-w-[calc(100vw-32px)] flex-col rounded-2xl border border-dark-3 bg-dark-1/95 p-4 text-white shadow-2xl backdrop-blur-xl animate-in slide-in-from-right duration-300">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-dark-3 pb-3 mb-3">
        <div className="flex items-center gap-2">
          <h2 className="text-sm font-bold text-white">Participants</h2>
          <span className="rounded-full bg-blue-900/60 px-2 py-0.5 text-[11px] font-semibold text-blue-300 border border-blue-700/50">
            {participantsCount}
          </span>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1 text-slate-400 hover:bg-dark-3 hover:text-white transition-colors"
          title="Close list"
        >
          <X size={18} />
        </button>
      </div>

      {/* Host Action Bar — visible only to the actual host */}
      {isHost && (
        <div className="flex items-center justify-between gap-2 mb-3 bg-dark-2/70 p-2 rounded-xl border border-dark-3/50">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-300">
            <Shield size={13} className="text-blue-400" />
            <span className="font-medium">Host Controls</span>
          </div>
          <button
            onClick={() => muteAllParticipants()}
            className="flex items-center gap-1 text-[11px] bg-red-600/20 hover:bg-red-600/30 text-red-300 px-2.5 py-1 rounded-lg border border-red-500/30 transition-colors font-medium"
            title="Mute all participants in call"
          >
            <VolumeX size={12} />
            <span>Mute All</span>
          </button>
        </div>
      )}

      {/* Participants List */}
      <div className="flex-1 overflow-y-auto space-y-2 pr-1 text-xs">
        {/* Local user entry */}
        <div className="flex items-center justify-between rounded-xl bg-dark-2/90 p-2.5 border border-dark-3/60">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-blue-600 font-bold text-white text-xs shrink-0 shadow-md">
              {user?.username ? user.username.charAt(0).toUpperCase() : 'Y'}
            </div>
            <div className="flex flex-col min-w-0">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-semibold truncate text-white">
                  {user?.username || 'You'}
                </span>
                <span className="text-[10px] text-slate-400 font-normal">(You)</span>
              </div>
              <div className="flex items-center gap-1 mt-0.5">
                {isHost ? (
                  <span className="flex items-center gap-1 rounded bg-blue-600 px-1.5 py-0.5 text-[9px] font-bold text-white border border-blue-400/30 tracking-wider">
                    <Shield size={9} className="fill-white" />
                    <span>HOST</span>
                  </span>
                ) : (
                  <span className="rounded bg-slate-700/80 px-1.5 py-0.5 text-[9px] font-medium text-slate-300 border border-slate-600/40 tracking-wider">
                    PARTICIPANT
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {isHandRaised && (
              <span className="flex items-center gap-0.5 rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-bold text-amber-300 border border-amber-500/30">
                ✋ Raised
              </span>
            )}
            {isMicMuted ? (
              <span className="text-red-400 bg-red-950/60 p-1 rounded-lg">
                <MicOff size={14} />
              </span>
            ) : (
              <span className="text-emerald-400 bg-emerald-950/60 p-1 rounded-lg">
                <Mic size={14} />
              </span>
            )}
          </div>
        </div>

        {/* Remote users list */}
        {remotePeers.map((peer) => {
          const peerHandRaised = raisedHands.get(peer.peerId);
          const isPinned = pinnedSpeakerId === peer.peerId;

          return (
            <div
              key={peer.peerId}
              className="flex items-center justify-between rounded-xl bg-dark-2/90 p-2.5 border border-dark-3/60 hover:border-dark-3 transition-colors"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="flex h-8 w-8 items-center justify-center rounded-full bg-purple-600 font-bold text-white text-xs shrink-0 shadow-md">
                  {peer.username ? peer.username.charAt(0).toUpperCase() : <User size={14} />}
                </div>
                <div className="flex flex-col min-w-0">
                  <span className="text-xs font-medium truncate text-white">
                    {peer.username}
                  </span>
                  <div className="flex items-center gap-1 mt-0.5">
                    {peer.isHost ? (
                      <span className="flex items-center gap-1 rounded bg-blue-600 px-1.5 py-0.5 text-[9px] font-bold text-white border border-blue-400/30 tracking-wider">
                        <Shield size={9} className="fill-white" />
                        <span>HOST</span>
                      </span>
                    ) : (
                      <span className="rounded bg-slate-700/80 px-1.5 py-0.5 text-[9px] font-medium text-slate-300 border border-slate-600/40 tracking-wider">
                        PARTICIPANT
                      </span>
                    )}
                    {peerHandRaised && (
                      <span className="text-[10px] font-semibold text-amber-300 flex items-center gap-0.5 ml-1">
                        ✋ Raised
                      </span>
                    )}
                  </div>
                </div>
              </div>

              {/* Action Buttons for participant */}
              <div className="flex items-center gap-1.5 shrink-0">
                {/* Pin button */}
                <button
                  onClick={() => setPinnedSpeakerId(isPinned ? null : peer.peerId)}
                  className={cn(
                    'p-1.5 rounded-lg transition-colors text-xs',
                    isPinned
                      ? 'bg-purple-600 text-white'
                      : 'text-slate-400 hover:text-white hover:bg-dark-3'
                  )}
                  title={isPinned ? 'Unpin' : 'Pin to spotlight'}
                >
                  {isPinned ? <PinOff size={13} /> : <Pin size={13} />}
                </button>

                {/* Mute button — only host can remote-mute */}
                {isHost && !peer.isMicMuted && (
                  <button
                    onClick={() => muteParticipant(peer.peerId)}
                    className="p-1.5 rounded-lg text-slate-400 hover:text-red-400 hover:bg-dark-3 transition-colors"
                    title={`Mute ${peer.username}`}
                  >
                    <MicOff size={13} />
                  </button>
                )}

                {/* Mic Status */}
                {peer.isMicMuted ? (
                  <span className="text-red-400 bg-red-950/60 p-1 rounded-lg" title="Muted">
                    <MicOff size={14} />
                  </span>
                ) : (
                  <span className="text-emerald-400 bg-emerald-950/60 p-1 rounded-lg" title="Unmuted">
                    <Mic size={14} />
                  </span>
                )}

                {/* Kick/Remove button — only host can kick */}
                {isHost && (
                  <button
                    onClick={() => handleKick(peer.peerId, peer.username)}
                    className="p-1.5 rounded-lg text-slate-400 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                    title={`Remove ${peer.username} from meeting`}
                  >
                    <UserMinus size={13} />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

export default CallParticipantsList;

