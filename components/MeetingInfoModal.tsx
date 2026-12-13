'use client';

import React from 'react';
import { X, Copy, Check, Info, Link, Shield, Users } from 'lucide-react';
import { useToast } from '@/components/ui/use-toast';
import { useWebRTC } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';

interface MeetingInfoModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const MeetingInfoModal: React.FC<MeetingInfoModalProps> = ({ isOpen, onClose }) => {
  const { roomId, participantsCount, isHost } = useWebRTC();
  const { user } = useGuestUser();
  const { toast } = useToast();

  if (!isOpen) return null;

  const baseUrl =
    process.env.NEXT_PUBLIC_BASE_URL ||
    (typeof window !== 'undefined' ? window.location.origin : '');
  const meetingLink = `${baseUrl}/meeting/${roomId}`;

  const copyToClipboard = (text: string, label: string) => {
    navigator.clipboard.writeText(text);
    toast({
      title: `${label} Copied`,
      description: 'Copied to clipboard. Share with others to invite them!',
    });
  };

  const copyFullInvitation = () => {
    const inviteText = `Join my multilingual video meeting:\nLink: ${meetingLink}\nMeeting ID: ${roomId}\n(Features self-hosted real-time AI live captions & speech translation)`;
    navigator.clipboard.writeText(inviteText);
    toast({
      title: 'Full Invitation Copied',
      description: 'Meeting link and details copied to clipboard.',
    });
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4 animate-in fade-in duration-150">
      <div className="relative w-full max-w-md rounded-3xl border border-dark-3 bg-dark-1 p-6 text-white shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-dark-3 pb-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600/20 text-blue-400">
              <Info size={20} />
            </div>
            <div>
              <h3 className="font-bold text-base text-white">Meeting Details</h3>
              <p className="text-xs text-slate-400">Joining and sharing information</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors"
          >
            <X size={16} />
          </button>
        </div>

        {/* Content */}
        <div className="mt-5 space-y-4 text-xs">
          {/* Meeting ID */}
          <div className="rounded-2xl bg-dark-2/90 p-3.5 border border-dark-3/60 flex items-center justify-between">
            <div>
              <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400 block mb-1">
                Meeting ID
              </span>
              <span className="font-mono text-sm font-semibold text-blue-300 select-all">
                {roomId || '—'}
              </span>
            </div>
            <button
              onClick={() => copyToClipboard(roomId || '', 'Meeting ID')}
              className="flex items-center gap-1 rounded-xl bg-dark-3 px-3 py-1.5 font-semibold text-slate-300 hover:text-white hover:bg-dark-4 transition-colors"
              title="Copy Meeting ID"
            >
              <Copy size={13} />
              <span>Copy</span>
            </button>
          </div>

          {/* Meeting Link */}
          <div className="rounded-2xl bg-dark-2/90 p-3.5 border border-dark-3/60">
            <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400 block mb-1">
              Joining Link
            </span>
            <div className="flex items-center justify-between gap-2 mt-1">
              <span className="truncate font-mono text-xs text-slate-200 select-all max-w-[240px]">
                {meetingLink}
              </span>
              <button
                onClick={() => copyToClipboard(meetingLink, 'Meeting Link')}
                className="flex items-center gap-1 rounded-xl bg-blue-600 px-3 py-1.5 font-semibold text-white hover:bg-blue-500 transition-colors shrink-0 shadow-sm"
                title="Copy Link"
              >
                <Link size={13} />
                <span>Copy Link</span>
              </button>
            </div>
          </div>

          {/* Quick Info Badges */}
          <div className="grid grid-cols-3 gap-2 text-[11px] text-slate-400 pt-1">
            <div className="flex items-center gap-1.5 rounded-xl bg-dark-3/50 p-2.5 border border-dark-3/40">
              <Users size={14} className="text-blue-400 shrink-0" />
              <span>
                <strong className="text-white font-semibold">{participantsCount}</strong> in call
              </span>
            </div>
            <div className="flex items-center gap-1.5 rounded-xl bg-dark-3/50 p-2.5 border border-dark-3/40">
              <Shield size={14} className={isHost ? "text-blue-400 shrink-0" : "text-slate-400 shrink-0"} />
              <span className={isHost ? "text-blue-300 font-semibold" : "text-slate-300 font-medium"}>
                {isHost ? 'Host' : 'Participant'}
              </span>
            </div>
            <div className="flex items-center gap-1.5 rounded-xl bg-dark-3/50 p-2.5 border border-dark-3/40">
              <span className="h-2 w-2 rounded-full bg-emerald-400 shrink-0" />
              <span className="text-emerald-300 font-medium">Self-Hosted P2P</span>
            </div>
          </div>

          {/* Action button: Copy all info */}
          <button
            onClick={copyFullInvitation}
            className="w-full flex items-center justify-center gap-2 rounded-2xl bg-dark-3 hover:bg-dark-4 border border-dark-4 py-2.5 text-xs font-semibold text-white transition-colors mt-2"
          >
            <Copy size={14} />
            <span>Copy Full Joining Info</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export default MeetingInfoModal;
