'use client';

import { useState, useMemo } from 'react';
import {
  FileText,
  Download,
  Copy,
  Check,
  Globe,
  Printer,
  X,
  Sparkles,
  CheckCircle2,
  TrendingUp,
  ListTodo,
  ShieldCheck,
} from 'lucide-react';
import {
  generateExecutiveMoM,
  formatMoMAsMarkdown,
  ExecutiveMeetingMinutes,
} from '@/lib/business-intelligence';
import { cn } from '@/lib/utils';
import { TranscriptItem } from './MeetingRoom';

interface MeetingSummaryModalProps {
  isOpen: boolean;
  onClose: () => void;
  transcripts: TranscriptItem[];
  meetingTitle?: string;
}

export default function MeetingSummaryModal({
  isOpen,
  onClose,
  transcripts,
  meetingTitle = 'International Business & Strategy Sync',
}: MeetingSummaryModalProps) {
  const [activeTab, setActiveTab] = useState<'summary' | 'decisions' | 'actions' | 'speakers'>('summary');
  const [isCopied, setIsCopied] = useState(false);

  // Generate structured MoM from transcripts
  const mom: ExecutiveMeetingMinutes = useMemo(() => {
    return generateExecutiveMoM(transcripts, meetingTitle);
  }, [transcripts, meetingTitle]);

  if (!isOpen) return null;

  const handleCopyMarkdown = async () => {
    const md = formatMoMAsMarkdown(mom);
    await navigator.clipboard.writeText(md);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2500);
  };

  const handleDownloadMarkdown = () => {
    const md = formatMoMAsMarkdown(mom);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Executive_MoM_${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const displayBullets = mom.executiveSummary;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 backdrop-blur-md p-4 animate-in fade-in duration-200">
      <div className="relative flex flex-col h-[85vh] w-full max-w-4xl rounded-3xl border border-blue-500/40 bg-dark-1 text-white shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-dark-3 px-6 py-4 bg-gradient-to-r from-blue-950/30 to-dark-1">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-blue-600/30 text-blue-400 border border-blue-500/40 shadow-lg shadow-blue-500/10">
              <FileText size={22} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-lg font-bold tracking-tight text-white">
                  Executive Minutes of the Meeting (MoM)
                </h2>
                <span className="rounded-full bg-blue-500/20 border border-blue-500/30 px-2.5 py-0.5 text-[10px] font-bold text-blue-300">
                  AI Intelligence
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                {mom.meetingTitle} · {mom.generatedAt} · ~{mom.durationMinutes} min
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">

            <button
              onClick={handleCopyMarkdown}
              className="flex items-center gap-1.5 rounded-xl bg-dark-3 hover:bg-dark-4 border border-dark-4 px-3 py-2 text-xs font-semibold text-white transition-all"
              title="Copy MoM as Markdown"
            >
              {isCopied ? <Check size={14} className="text-green-400" /> : <Copy size={14} />}
              <span>{isCopied ? 'Copied!' : 'Copy'}</span>
            </button>

            <button
              onClick={handleDownloadMarkdown}
              className="flex items-center gap-1.5 rounded-xl bg-blue-600 hover:bg-blue-500 px-3 py-2 text-xs font-semibold text-white shadow-lg shadow-blue-600/20 transition-all"
              title="Download Markdown Report"
            >
              <Download size={14} />
              <span>Export .MD</span>
            </button>

            <button
              onClick={onClose}
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors ml-2"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="flex border-b border-dark-3 px-6 gap-2 bg-dark-2/40">
          <button
            onClick={() => setActiveTab('summary')}
            className={cn(
              'flex items-center gap-2 py-3 px-3 text-xs font-semibold border-b-2 transition-all',
              activeTab === 'summary'
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            )}
          >
            <Sparkles size={15} />
            Executive Summary
          </button>
          <button
            onClick={() => setActiveTab('decisions')}
            className={cn(
              'flex items-center gap-2 py-3 px-3 text-xs font-semibold border-b-2 transition-all',
              activeTab === 'decisions'
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            )}
          >
            <ShieldCheck size={15} />
            Commercial & Strategic Decisions ({mom.commercialDecisions.length})
          </button>
          <button
            onClick={() => setActiveTab('actions')}
            className={cn(
              'flex items-center gap-2 py-3 px-3 text-xs font-semibold border-b-2 transition-all',
              activeTab === 'actions'
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            )}
          >
            <ListTodo size={15} />
            Action Items ({mom.actionItems.length})
          </button>
          <button
            onClick={() => setActiveTab('speakers')}
            className={cn(
              'flex items-center gap-2 py-3 px-3 text-xs font-semibold border-b-2 transition-all',
              activeTab === 'speakers'
                ? 'border-blue-500 text-blue-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            )}
          >
            <TrendingUp size={15} />
            Participation & Voice Share
          </button>
        </div>

        {/* Content Area */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">

          {/* TAB 1: EXECUTIVE SUMMARY */}
          {activeTab === 'summary' && (
            <div className="space-y-4">
              <div className="rounded-2xl border border-dark-3 bg-dark-2/60 p-5 space-y-3 shadow-sm">
                <h3 className="text-xs font-bold uppercase tracking-wider text-blue-400">
                  Key Discussion Points & Outcomes
                </h3>
                <ul className="space-y-2.5">
                  {displayBullets.map((bullet, i) => (
                    <li key={i} className="flex items-start gap-3 text-sm text-slate-200 leading-relaxed">
                      <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-500/20 text-blue-400 text-xs font-bold mt-0.5">
                        {i + 1}
                      </span>
                      <span>{bullet}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-dark-3 bg-dark-2/40 p-4">
                  <span className="text-xs font-semibold text-slate-400">Total Transcripts Processed</span>
                  <p className="text-2xl font-bold text-white mt-1">{transcripts.length}</p>
                </div>
                <div className="rounded-2xl border border-dark-3 bg-dark-2/40 p-4">
                  <span className="text-xs font-semibold text-slate-400">Language Environment</span>
                  <p className="text-2xl font-bold text-emerald-400 mt-1">Multilingual AI Verified</p>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: COMMERCIAL & STRATEGIC DECISIONS */}
          {activeTab === 'decisions' && (
            <div className="space-y-3">
              {mom.commercialDecisions.map((dec) => (
                <div
                  key={dec.id}
                  className="flex items-start justify-between gap-4 rounded-2xl border border-dark-3 bg-dark-2/60 p-4 transition-all hover:border-blue-500/40"
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={cn(
                          'rounded-md px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider',
                          dec.category === 'Commercial' && 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30',
                          dec.category === 'Technical' && 'bg-blue-500/20 text-blue-300 border border-blue-500/30',
                          dec.category === 'Strategic' && 'bg-purple-500/20 text-purple-300 border border-purple-500/30',
                          dec.category === 'Operational' && 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                        )}
                      >
                        {dec.category}
                      </span>
                      <span className="text-xs text-slate-400 font-medium">
                        Decided by: <strong className="text-white">{dec.decidedBy}</strong>
                      </span>
                    </div>
                    <p className="text-sm font-medium text-slate-100 leading-snug pt-1">
                      {dec.decision}
                    </p>
                  </div>
                  <CheckCircle2 size={18} className="text-emerald-400 shrink-0 mt-1" />
                </div>
              ))}
            </div>
          )}

          {/* TAB 3: ACTION ITEMS MATRIX */}
          {activeTab === 'actions' && (
            <div className="space-y-3">
              {mom.actionItems.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-4 rounded-2xl border border-dark-3 bg-dark-2/60 p-4 transition-all hover:border-blue-500/30"
                >
                  <div className="flex items-center gap-3">
                    <input
                      type="checkbox"
                      className="h-4 w-4 rounded border-gray-600 bg-dark-3 text-blue-600 focus:ring-blue-500 cursor-pointer"
                    />
                    <div>
                      <p className="text-sm font-medium text-white">{item.task}</p>
                      <p className="text-xs text-slate-400 mt-0.5">
                        Assignee: <strong className="text-blue-300">{item.assignee}</strong> · Due: <strong className="text-slate-200">{item.deadline}</strong>
                      </p>
                    </div>
                  </div>

                  <span
                    className={cn(
                      'rounded-md px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider',
                      item.priority === 'High' ? 'bg-red-500/20 text-red-300 border border-red-500/30' : 'bg-slate-700 text-slate-300'
                    )}
                  >
                    {item.priority}
                  </span>
                </div>
              ))}
            </div>
          )}

          {/* TAB 4: PARTICIPATION & AIRTIME SHARE */}
          {activeTab === 'speakers' && (
            <div className="space-y-4">
              <p className="text-xs text-slate-400">
                Participation metrics calculated from speech recognition word counts across the meeting.
              </p>
              <div className="space-y-3">
                {mom.speakerContributions.map((speaker, i) => (
                  <div key={i} className="rounded-2xl border border-dark-3 bg-dark-2/60 p-4 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-white text-sm">{speaker.speakerName}</span>
                      <span className="font-mono text-blue-400 font-bold text-sm">{speaker.percentage}%</span>
                    </div>
                    <div className="h-2.5 w-full bg-dark-3 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-blue-500 to-indigo-500 rounded-full transition-all duration-300"
                        style={{ width: `${speaker.percentage}%` }}
                      />
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-slate-400 pt-1">
                      <span>{speaker.wordCount} words spoken</span>
                      <span>{speaker.turnCount} speaker turns</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
