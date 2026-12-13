'use client';

import { useMemo } from 'react';
import {
  Zap,
  Clock,
  CheckCircle2,
  Users,
  X,
  Sparkles,
  ArrowRight,
} from 'lucide-react';
import { generateExecutiveMoM } from '@/lib/business-intelligence';
import { TranscriptItem } from './MeetingRoom';

interface CatchMeUpModalProps {
  isOpen: boolean;
  onClose: () => void;
  transcripts: TranscriptItem[];
}

export default function CatchMeUpModal({
  isOpen,
  onClose,
  transcripts,
}: CatchMeUpModalProps) {
  const briefing = useMemo(() => {
    const mom = generateExecutiveMoM(transcripts);
    const lastTranscript = transcripts[transcripts.length - 1];

    return {
      duration: mom.durationMinutes,
      topPoints: mom.executiveSummary.slice(0, 3),
      keyDecisions: mom.commercialDecisions.slice(0, 2),
      activeSpeaker: lastTranscript?.speakerName || 'Meeting Group',
      currentTopic: lastTranscript?.originalText
        ? lastTranscript.originalText.length > 110
          ? `${lastTranscript.originalText.slice(0, 107)}...`
          : lastTranscript.originalText
        : 'Discussion in progress',
      speakerCount: mom.speakerContributions.length,
    };
  }, [transcripts]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4 animate-in fade-in duration-200">
      <div className="relative w-full max-w-lg rounded-3xl border border-amber-500/40 bg-dark-1 text-white shadow-2xl overflow-hidden">
        {/* Top gradient bar */}
        <div className="h-1.5 w-full bg-gradient-to-r from-amber-400 via-orange-500 to-yellow-300" />

        <div className="p-6 space-y-5">
          {/* Header */}
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-amber-500/20 text-amber-400 border border-amber-500/30 shadow-md">
                <Zap size={18} />
              </div>
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-1.5">
                  <span>Executive Catch-Up</span>
                  <span className="rounded-full bg-amber-500/20 text-amber-300 px-2 py-0.5 text-[10px] font-bold border border-amber-500/30">
                    30-sec Briefing
                  </span>
                </h3>
                <p className="text-xs text-slate-400">
                  Quick summary of what you missed before joining
                </p>
              </div>
            </div>

            <button
              onClick={onClose}
              className="text-slate-400 hover:text-white p-1 rounded-lg hover:bg-dark-3 transition-colors"
            >
              <X size={18} />
            </button>
          </div>

          {/* Current Status Card */}
          <div className="rounded-2xl border border-dark-3 bg-dark-2/80 p-3.5 flex items-center justify-between text-xs">
            <div className="flex items-center gap-2 text-slate-300">
              <Clock size={14} className="text-amber-400" />
              <span>Meeting in progress: ~{briefing.duration} mins</span>
            </div>
            <div className="flex items-center gap-2 text-slate-300">
              <Users size={14} className="text-blue-400" />
              <span>{briefing.speakerCount} Active Contributors</span>
            </div>
          </div>

          {/* Core Discussion Points */}
          <div className="space-y-2">
            <h4 className="text-[11px] font-bold uppercase tracking-wider text-amber-400 flex items-center gap-1.5">
              <Sparkles size={13} />
              Key Points Discussed So Far
            </h4>
            <div className="space-y-2">
              {briefing.topPoints.map((point, i) => (
                <div
                  key={i}
                  className="flex items-start gap-2.5 rounded-xl bg-dark-2/40 border border-dark-3 p-2.5 text-xs text-slate-200"
                >
                  <span className="h-4 w-4 shrink-0 rounded-full bg-amber-500/20 text-amber-300 flex items-center justify-center text-[10px] font-bold mt-0.5">
                    {i + 1}
                  </span>
                  <span>{point}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Decisions Reached */}
          {briefing.keyDecisions.length > 0 && (
            <div className="space-y-2">
              <h4 className="text-[11px] font-bold uppercase tracking-wider text-emerald-400 flex items-center gap-1.5">
                <CheckCircle2 size={13} />
                Decisions Agreed Upon
              </h4>
              <div className="space-y-1.5">
                {briefing.keyDecisions.map((dec) => (
                  <div
                    key={dec.id}
                    className="flex items-center justify-between rounded-xl bg-emerald-500/10 border border-emerald-500/20 px-3 py-2 text-xs text-emerald-200"
                  >
                    <span>{dec.decision}</span>
                    <span className="text-[10px] text-emerald-400 font-bold shrink-0 ml-2">
                      ✓ {dec.category}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Active Topic Banner */}
          <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 p-3 text-xs space-y-1">
            <span className="text-[10px] font-bold text-blue-300 uppercase tracking-wider">
              Currently on the Floor ({briefing.activeSpeaker}):
            </span>
            <p className="text-slate-200 font-medium italic">
              &ldquo;{briefing.currentTopic}&rdquo;
            </p>
          </div>

          {/* Close Action */}
          <button
            onClick={onClose}
            className="w-full flex items-center justify-center gap-2 rounded-2xl bg-amber-500 hover:bg-amber-600 px-4 py-3 text-xs font-bold text-black transition-all shadow-lg shadow-amber-500/20"
          >
            <span>Understood, Jump In</span>
            <ArrowRight size={14} />
          </button>
        </div>
      </div>
    </div>
  );
}
