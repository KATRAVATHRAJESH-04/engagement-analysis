'use client';

import { useState, useMemo } from 'react';
import {
  DollarSign,
  Clock,
  Gauge,
  ChevronDown,
  ChevronUp,
  X,
  Globe,
  Sparkles,
} from 'lucide-react';
import {
  detectCurrencyMentions,
  detectTimezoneProposals,
  calculateSpeakingPace,
  CurrencyConversion,
} from '@/lib/business-intelligence';
import { cn } from '@/lib/utils';
import { TranscriptItem } from './MeetingRoom';

interface GlobalBusinessHUDProps {
  transcripts: TranscriptItem[];
  isOpen: boolean;
  onClose: () => void;
}

export default function GlobalBusinessHUD({
  transcripts,
  isOpen,
  onClose,
}: GlobalBusinessHUDProps) {
  const [targetCurrency, setTargetCurrency] = useState('USD');
  const [isCollapsed, setIsCollapsed] = useState(false);

  // Analyze currency mentions across recent transcripts
  const currencyMatches = useMemo(() => {
    const allMatches: CurrencyConversion[] = [];
    // Take the last 15 transcripts
    const recent = transcripts.slice(-15);
    for (const t of recent) {
      const found = detectCurrencyMentions(t.originalText, targetCurrency);
      for (const f of found) {
        if (!allMatches.some((m) => m.originalText === f.originalText)) {
          allMatches.push(f);
        }
      }
    }
    return allMatches;
  }, [transcripts, targetCurrency]);

  // Analyze timezone proposals
  const timezoneMatches = useMemo(() => {
    const all: string[] = [];
    const recent = transcripts.slice(-15);
    for (const t of recent) {
      const found = detectTimezoneProposals(t.originalText);
      for (const f of found) {
        if (!all.includes(f.originalText)) {
          all.push(f.originalText);
        }
      }
    }
    return all;
  }, [transcripts]);

  // Speaking Pace Calculation for recent speech
  const paceStatus = useMemo(() => {
    if (transcripts.length === 0) {
      return calculateSpeakingPace(0, 0);
    }
    const recent = transcripts.slice(-3);
    const words = recent.reduce(
      (acc, curr) => acc + curr.originalText.trim().split(/\s+/).filter(Boolean).length,
      0
    );
    // Approximate duration in seconds for recent turns
    const duration = Math.max(10, recent.length * 8);
    return calculateSpeakingPace(words, duration);
  }, [transcripts]);

  if (!isOpen) return null;

  return (
    <div className="fixed top-20 right-4 z-40 w-80 rounded-2xl border border-blue-500/30 bg-dark-1/95 p-4 shadow-2xl backdrop-blur-md text-white animate-in slide-in-from-right-5 duration-200">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-dark-3 pb-2.5 mb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-600/20 text-blue-400">
            <Sparkles size={16} />
          </div>
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-blue-400">
              Global Business HUD
            </h3>
            <p className="text-[10px] text-slate-400">Cross-Border Intelligence</p>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <button
            onClick={() => setIsCollapsed(!isCollapsed)}
            className="text-slate-400 hover:text-white p-1 rounded-lg hover:bg-dark-3 transition-colors"
            title={isCollapsed ? 'Expand HUD' : 'Collapse HUD'}
          >
            {isCollapsed ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
          </button>
          <button
            onClick={onClose}
            className="text-slate-400 hover:text-white p-1 rounded-lg hover:bg-dark-3 transition-colors"
            title="Close HUD"
          >
            <X size={15} />
          </button>
        </div>
      </div>

      {!isCollapsed && (
        <div className="flex flex-col gap-3.5 text-xs">
          {/* Speaking Pace Radar */}
          <div className="rounded-xl border border-dark-3 bg-dark-2/70 p-2.5">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[11px] font-medium text-slate-400 flex items-center gap-1">
                <Gauge size={13} className="text-sky-400" />
                Pace Radar
              </span>
              <span
                className={cn(
                  'rounded-full px-2 py-0.5 text-[10px] font-bold border',
                  paceStatus.colorClass
                )}
              >
                {paceStatus.label}
              </span>
            </div>
            <p className="text-[11px] text-slate-300 leading-tight">
              {paceStatus.advice}
            </p>
          </div>

          {/* Real-time Currency Converter */}
          <div className="rounded-xl border border-dark-3 bg-dark-2/70 p-2.5">
            <div className="flex items-center justify-between mb-2">
              <span className="text-[11px] font-medium text-slate-400 flex items-center gap-1">
                <DollarSign size={13} className="text-emerald-400" />
                Auto Currency Normalizer
              </span>
              <select
                value={targetCurrency}
                onChange={(e) => setTargetCurrency(e.target.value)}
                className="rounded bg-dark-3 border border-dark-4 px-1.5 py-0.5 text-[10px] text-white focus:outline-none focus:border-blue-500"
              >
                {['USD', 'EUR', 'GBP', 'INR', 'JPY', 'CAD', 'AUD', 'CNY'].map((cur) => (
                  <option key={cur} value={cur}>
                    ➔ {cur}
                  </option>
                ))}
              </select>
            </div>

            {currencyMatches.length > 0 ? (
              <div className="flex flex-col gap-1.5">
                {currencyMatches.map((m, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between rounded-lg bg-dark-3/60 px-2 py-1 text-[11px] border border-white/5"
                  >
                    <span className="font-semibold text-emerald-300 font-mono">
                      {m.originalText}
                    </span>
                    <span className="text-slate-300 font-medium">
                      ≈ {targetCurrency} {m.convertedAmount.toLocaleString()}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500 italic">
                Listening for amounts (e.g. &ldquo;€45,000&rdquo;, &ldquo;$10k&rdquo;)…
              </p>
            )}
          </div>

          {/* Timezone Normalizer */}
          <div className="rounded-xl border border-dark-3 bg-dark-2/70 p-2.5">
            <span className="text-[11px] font-medium text-slate-400 flex items-center gap-1 mb-1.5">
              <Clock size={13} className="text-amber-400" />
              Timezone Normalizer
            </span>
            {timezoneMatches.length > 0 ? (
              <div className="flex flex-col gap-1.5">
                {timezoneMatches.map((t, i) => (
                  <div
                    key={i}
                    className="flex items-center justify-between rounded-lg bg-dark-3/60 px-2 py-1 text-[11px] border border-white/5"
                  >
                    <span className="font-medium text-amber-300">{t}</span>
                    <span className="text-slate-300 text-[10px]">
                      (User Local Time Match)
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-slate-500 italic">
                Listening for times (e.g. &ldquo;3 PM EST&rdquo;, &ldquo;10 AM GMT&rdquo;)…
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
