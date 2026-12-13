'use client';

import React, { useState, useEffect, useRef } from 'react';
import { X, Send, MessageSquare } from 'lucide-react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';
import { cn } from '@/lib/utils';

interface MeetingChatProps {
  onClose: () => void;
}

export const MeetingChat: React.FC<MeetingChatProps> = ({
  onClose,
}) => {
  const { chatMessages, sendChatMessage, resetUnreadChatCount } = useWebRTC();
  const { user } = useGuestUser();
  const [inputText, setInputText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Clear unread count on open
  useEffect(() => {
    resetUnreadChatCount();
  }, [resetUnreadChatCount]);

  // Auto-scroll on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    resetUnreadChatCount();
  }, [chatMessages, resetUnreadChatCount]);

  const handleSend = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!inputText.trim()) return;

    const textToSend = inputText;
    setInputText('');
    await sendChatMessage(textToSend);
  };

  return (
    <div className="flex h-full w-[340px] max-w-[calc(100vw-32px)] flex-col rounded-2xl border border-dark-3 bg-dark-1/95 p-4 text-white shadow-2xl backdrop-blur-xl animate-in slide-in-from-right duration-300">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-dark-3 pb-3">
        <div className="flex items-center gap-2">
          <MessageSquare size={18} className="text-blue-400" />
          <h2 className="text-sm font-bold text-white">In-Call Chat</h2>
          <span className="rounded-full bg-blue-900/60 px-2 py-0.5 text-[11px] font-semibold text-blue-300 border border-blue-700/50">
            {chatMessages.length}
          </span>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg p-1 text-slate-400 hover:bg-dark-3 hover:text-white transition-colors"
          title="Close chat"
        >
          <X size={18} />
        </button>
      </div>

      <div className="mt-2 rounded-lg bg-dark-2/60 px-3 py-1.5 text-[11px] text-slate-400 border border-dark-3/40">
        Messages are visible to all meeting participants.
      </div>

      {/* Messages List */}
      <div className="flex-1 overflow-y-auto py-3 space-y-3 pr-1 text-xs">
        {chatMessages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center text-slate-500 gap-2 py-10">
            <MessageSquare size={32} className="opacity-30" />
            <p className="font-medium text-slate-400">No messages yet</p>
            <p className="text-[11px] text-slate-500 max-w-[200px]">
              Start the conversation or ask a question in the meeting.
            </p>
          </div>
        ) : (
          chatMessages.map((msg) => {
            const isOwn = msg.senderId === user.id;

            return (
              <div
                key={msg.id}
                className={cn('flex flex-col gap-1', isOwn ? 'items-end' : 'items-start')}
              >
                <div className="flex items-center gap-1.5 text-[10px] text-slate-400 px-1">
                  {!isOwn && (
                    <span className="font-semibold text-blue-300">{msg.senderName}</span>
                  )}
                  <span>
                    {new Date(msg.timestamp).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </span>
                </div>

                <div
                  className={cn(
                    'max-w-[85%] rounded-2xl px-3.5 py-2 text-xs leading-relaxed break-words shadow-sm',
                    isOwn
                      ? 'bg-blue-600 text-white rounded-br-none'
                      : 'bg-dark-3 text-slate-100 rounded-bl-none border border-dark-4'
                  )}
                >
                  <p>{msg.text}</p>
                </div>
              </div>
            );
          })
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input Box */}
      <form onSubmit={handleSend} className="pt-2 border-t border-dark-3">
        <div className="flex items-center gap-2 rounded-xl bg-dark-3/90 px-3 py-1.5 border border-dark-4 focus-within:border-blue-500">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Send a message..."
            className="flex-1 bg-transparent text-xs text-white placeholder-slate-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={!inputText.trim()}
            className={cn(
              'flex h-7 w-7 items-center justify-center rounded-lg transition-all duration-150',
              inputText.trim()
                ? 'bg-blue-600 text-white hover:bg-blue-500 shadow-md shadow-blue-500/20'
                : 'text-slate-500 opacity-40 cursor-not-allowed'
            )}
            title="Send Message"
          >
            <Send size={13} />
          </button>
        </div>
      </form>
    </div>
  );
};

export default MeetingChat;
