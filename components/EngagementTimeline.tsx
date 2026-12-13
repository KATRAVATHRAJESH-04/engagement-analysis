/**
 * components/EngagementTimeline.tsx
 * Smooth SVG sparkline chart visualizing real-time meeting engagement trends.
 */

'use client';

import React from 'react';
import { EngagementLevel } from '@/types/engagement';

interface EngagementTimelineProps {
  history: { timestamp: string; meetingScore: number | null }[];
  currentLevel: EngagementLevel | null;
  className?: string;
}

export const EngagementTimeline: React.FC<EngagementTimelineProps> = ({
  history,
  currentLevel,
  className = '',
}) => {
  const validHistory = history.filter((h) => h.meetingScore !== null && !isNaN(h.meetingScore as number));

  if (!validHistory || validHistory.length < 2) {
    return (
      <div className={`flex h-20 items-center justify-center rounded-xl bg-dark-3/50 border border-white/5 p-4 text-xs text-slate-400 ${className}`}>
        Collecting engagement timeline data...
      </div>
    );
  }

  const width = 320;
  const height = 70;
  const padding = 10;

  const scores = validHistory.map((h) => h.meetingScore as number);
  const minScore = 0;
  const maxScore = 100;

  const points = scores.map((score, index) => {
    const x = padding + (index / (scores.length - 1)) * (width - 2 * padding);
    const y = height - padding - ((score - minScore) / (maxScore - minScore)) * (height - 2 * padding);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const pathD = `M ${points.join(' L ')}`;
  const areaD = `${pathD} L ${(width - padding).toFixed(1)},${height - padding} L ${padding},${height - padding} Z`;

  const getStrokeColor = (level: EngagementLevel | null) => {
    switch (level) {
      case 'Very High':
        return '#10b981';
      case 'High':
        return '#06b6d4';
      case 'Low':
        return '#f59e0b';
      case 'Very Low':
        return '#f43f5e';
      default:
        return '#64748b';
    }
  };

  const strokeColor = getStrokeColor(currentLevel);
  const safeLevelStr = (currentLevel || 'none').toLowerCase().replace(/\s+/g, '-');
  const gradientId = `timeline-grad-${safeLevelStr}`;

  return (
    <div className={`rounded-xl bg-dark-3/60 border border-white/10 p-3 shadow-inner ${className}`}>
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-medium tracking-wide uppercase text-slate-400">
          Engagement Trend (Past 2.5 min)
        </span>
        <span className="text-[11px] font-semibold" style={{ color: strokeColor }}>
          {currentLevel ? `${currentLevel}` : 'Analyzing...'}
        </span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-16 overflow-visible">
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={strokeColor} stopOpacity="0.3" />
            <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
          </linearGradient>
        </defs>

        {/* Shaded Area Below Sparkline */}
        <path d={areaD} fill={`url(#${gradientId})`} />

        {/* Sparkline Path */}
        <path
          d={pathD}
          fill="none"
          stroke={strokeColor}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="transition-all duration-300"
        />

        {/* Pulsing indicator dot on latest point */}
        {points.length > 0 && (
          <circle
            cx={points[points.length - 1].split(',')[0]}
            cy={points[points.length - 1].split(',')[1]}
            r="4"
            fill={strokeColor}
            className="animate-ping opacity-75 origin-center"
          />
        )}
      </svg>
    </div>
  );
};
