'use client';

import React, { useEffect, useState } from 'react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { cn } from '@/lib/utils';

export const REACTION_EMOJIS = ['👏', '❤️', '👍', '😂', '😮', '🎉'];

interface ActiveFloatingEmoji {
  id: string;
  emoji: string;
  senderName: string;
  leftPercent: number;
}

export const ReactionsOverlay: React.FC = () => {
  const { recentReactions } = useWebRTC();
  const [floatingItems, setFloatingItems] = useState<ActiveFloatingEmoji[]>([]);

  useEffect(() => {
    if (recentReactions.length === 0) return;
    const latest = recentReactions[recentReactions.length - 1];

    // Generate random left position between 25% and 75%
    const leftPercent = 25 + Math.random() * 50;

    const newItem: ActiveFloatingEmoji = {
      id: latest.id,
      emoji: latest.emoji,
      senderName: latest.senderName,
      leftPercent,
    };

    setFloatingItems((prev) => [...prev, newItem]);

    const timer = setTimeout(() => {
      setFloatingItems((prev) => prev.filter((item) => item.id !== newItem.id));
    }, 2800);

    return () => clearTimeout(timer);
  }, [recentReactions]);

  return (
    <div className="pointer-events-none fixed inset-0 z-50 overflow-hidden">
      {floatingItems.map((item) => (
        <div
          key={item.id}
          className="absolute bottom-24 flex flex-col items-center animate-reaction-float"
          style={{ left: `${item.leftPercent}%` }}
        >
          <span className="text-4xl filter drop-shadow-md select-none">{item.emoji}</span>
          <span className="rounded-full bg-black/60 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur-sm mt-1">
            {item.senderName}
          </span>
        </div>
      ))}
    </div>
  );
};

export const ReactionPicker: React.FC<{
  onSelect?: () => void;
  className?: string;
}> = ({ onSelect, className }) => {
  const { sendReaction } = useWebRTC();

  const handleSelect = (emoji: string) => {
    sendReaction(emoji);
    if (onSelect) onSelect();
  };

  return (
    <div
      className={cn(
        'flex items-center gap-1.5 rounded-full border border-dark-3 bg-dark-1/95 p-1.5 shadow-2xl backdrop-blur-md',
        className
      )}
    >
      {REACTION_EMOJIS.map((emoji) => (
        <button
          key={emoji}
          onClick={() => handleSelect(emoji)}
          className="flex h-9 w-9 items-center justify-center rounded-full text-xl transition-all duration-150 hover:scale-125 hover:bg-dark-3 active:scale-95"
          title={`React with ${emoji}`}
        >
          {emoji}
        </button>
      ))}
    </div>
  );
};

export default ReactionsOverlay;
