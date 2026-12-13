'use client';

import React from 'react';
import { CaptionItem } from '@/hooks/useLanguageBarrier';
import { getLanguageName } from '@/constants/languages';
import { MessageSquareQuote, Volume2 } from 'lucide-react';

interface LiveCaptionsProps {
  captions: CaptionItem[];
  isRecording?: boolean;
  targetLanguage: string;
}

export const LiveCaptions = React.memo(({ captions, isRecording, targetLanguage }: LiveCaptionsProps) => {
  if (!captions || captions.length === 0) {
    if (!isRecording) return null;
    return (
      <div
        data-testid="live-captions-overlay"
        className="fixed bottom-28 left-1/2 -translate-x-1/2 z-[9999] pointer-events-none transition-all duration-300 ease-out"
      >
        <div className="flex items-center gap-2 bg-black/80 backdrop-blur-md border border-white/15 rounded-full px-4 py-1.5 shadow-2xl text-xs text-slate-300 animate-in fade-in duration-300">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
          <span className="font-medium text-emerald-300">Captions active</span>
          <span className="text-white/40">•</span>
          <span className="text-white/70">Listening to audio...</span>
        </div>
      </div>
    );
  }

  return (
    <div
      data-testid="live-captions-overlay"
      className="fixed bottom-28 left-1/2 -translate-x-1/2 z-[9999] w-[92%] max-w-2xl pointer-events-none transition-all duration-300 ease-out"
    >
      <div className="flex flex-col gap-2.5">
        {captions.map((caption) => {
          const hasTranslation =
            Boolean(caption.originalText &&
            caption.translatedText &&
            caption.originalText.trim() !== caption.translatedText.trim());

          const sourceLangDisplay = getLanguageName(caption.sourceLanguage);
          const targetLangDisplay = getLanguageName(caption.targetLanguage || targetLanguage);

          return (
            <div
              key={caption.id}
              className="bg-black/80 backdrop-blur-md border border-white/15 rounded-2xl px-4 py-3 shadow-2xl animate-in fade-in slide-in-from-bottom-2 duration-300"
            >
              {/* Speaker and Language Header */}
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-xs sm:text-sm text-blue-400">
                    {caption.speakerName}
                  </span>
                  <span className="text-white/40 text-xs">•</span>
                  <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-blue-500/20 text-blue-300 border border-blue-500/30">
                    {sourceLangDisplay}
                  </span>
                  {hasTranslation && (
                    <>
                      <span className="text-white/40 text-xs">→</span>
                      <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                        {targetLangDisplay}
                      </span>
                    </>
                  )}
                </div>

                {isRecording && (
                  <span className="flex items-center gap-1 text-[10px] text-emerald-400 font-mono">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    LIVE
                  </span>
                )}
              </div>

              {/* Original spoken text (subtle if translated) */}
              {hasTranslation && (
                <p className="text-xs text-white/50 mb-1 leading-relaxed italic">
                  "{caption.originalText}"
                </p>
              )}

              {/* Primary caption text (translated or original) */}
              <p className="text-white text-sm sm:text-base font-medium leading-snug drop-shadow-sm">
                {caption.translatedText || caption.originalText}
              </p>
            </div>
          );
        })}
      </div>
    </div>
  );
});

LiveCaptions.displayName = 'LiveCaptions';
