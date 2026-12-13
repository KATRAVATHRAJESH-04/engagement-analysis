'use client';

import { useState } from 'react';
import {
  BarChart3,
  Plus,
  Trash2,
  X,
  CheckCircle2,
  Lock,
  Vote,
} from 'lucide-react';
import { useWebRTC } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';
import { cn } from '@/lib/utils';

interface MeetingPollsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export default function MeetingPollsModal({
  isOpen,
  onClose,
}: MeetingPollsModalProps) {
  const { polls, createPoll, votePoll, endPoll } = useWebRTC();
  const { user } = useGuestUser();

  const [mode, setMode] = useState<'view' | 'create'>('view');
  const [question, setQuestion] = useState('');
  const [options, setOptions] = useState<string[]>(['', '']);
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (!isOpen) return null;

  const handleAddOption = () => {
    if (options.length < 5) {
      setOptions([...options, '']);
    }
  };

  const handleRemoveOption = (index: number) => {
    if (options.length > 2) {
      setOptions(options.filter((_, i) => i !== index));
    }
  };

  const handleOptionChange = (text: string, index: number) => {
    const updated = [...options];
    updated[index] = text;
    setOptions(updated);
  };

  const handleCreatePoll = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    const validOptions = options.map((o) => o.trim()).filter(Boolean);
    if (validOptions.length < 2) return;

    setIsSubmitting(true);
    try {
      await createPoll(question.trim(), validOptions);
      setQuestion('');
      setOptions(['', '']);
      setMode('view');
    } catch (err) {
      console.error('Failed to create poll:', err);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4 animate-in fade-in duration-200">
      <div className="relative flex flex-col h-[75vh] w-full max-w-lg rounded-3xl border border-blue-500/30 bg-dark-1 text-white shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-dark-3 px-6 py-4 bg-dark-2/40">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600/20 text-blue-400 border border-blue-500/30">
              <BarChart3 size={18} />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Live In-Meeting Polls</h3>
              <p className="text-[11px] text-slate-400">Synchronized real-time voting</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setMode(mode === 'view' ? 'create' : 'view')}
              className="flex items-center gap-1.5 rounded-xl bg-blue-600 hover:bg-blue-500 px-3 py-1.5 text-xs font-semibold text-white transition-all shadow-md"
            >
              {mode === 'view' ? (
                <>
                  <Plus size={14} />
                  <span>New Poll</span>
                </>
              ) : (
                <span>View Polls</span>
              )}
            </button>
            <button
              onClick={onClose}
              className="flex h-8 w-8 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-6">
          {mode === 'create' ? (
            <form onSubmit={handleCreatePoll} className="space-y-4">
              <div>
                <label className="text-xs font-semibold text-slate-300 mb-1.5 block">
                  Poll Question
                </label>
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="e.g. Approve the international launch schedule?"
                  className="w-full rounded-xl bg-dark-3 border border-dark-4 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-blue-500"
                  required
                />
              </div>

              <div className="space-y-2">
                <label className="text-xs font-semibold text-slate-300 block">
                  Options (Minimum 2)
                </label>
                {options.map((opt, i) => (
                  <div key={i} className="flex items-center gap-2">
                    <input
                      type="text"
                      value={opt}
                      onChange={(e) => handleOptionChange(e.target.value, i)}
                      placeholder={`Option ${i + 1}`}
                      className="flex-1 rounded-xl bg-dark-3 border border-dark-4 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-blue-500"
                      required
                    />
                    {options.length > 2 && (
                      <button
                        type="button"
                        onClick={() => handleRemoveOption(i)}
                        className="text-slate-400 hover:text-red-400 p-2 rounded-lg"
                      >
                        <Trash2 size={15} />
                      </button>
                    )}
                  </div>
                ))}
                {options.length < 5 && (
                  <button
                    type="button"
                    onClick={handleAddOption}
                    className="flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 font-medium pt-1"
                  >
                    <Plus size={14} />
                    <span>Add another option</span>
                  </button>
                )}
              </div>

              <button
                type="submit"
                disabled={isSubmitting || !question.trim()}
                className="w-full rounded-2xl bg-blue-600 hover:bg-blue-500 disabled:opacity-50 py-3 text-xs font-bold text-white transition-all shadow-lg shadow-blue-600/20 mt-4"
              >
                {isSubmitting ? 'Launching Poll…' : 'Launch Poll to Room'}
              </button>
            </form>
          ) : polls.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full text-slate-400 gap-3 text-center">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-dark-3 text-slate-500">
                <Vote size={28} />
              </div>
              <div>
                <p className="text-sm font-semibold text-white">No active polls</p>
                <p className="text-xs text-slate-500 mt-0.5">
                  Click &ldquo;New Poll&rdquo; above to ask participants a question.
                </p>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {polls.map((poll) => {
                const hasVoted = poll.votedUserIds.includes(user.id);
                const isCreator = poll.creatorId === user.id;

                return (
                  <div
                    key={poll.id}
                    className="rounded-2xl border border-dark-3 bg-dark-2/60 p-4 space-y-3"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <h4 className="text-sm font-bold text-white leading-snug">
                          {poll.question}
                        </h4>
                        <p className="text-[11px] text-slate-400 mt-0.5">
                          Asked by {poll.creatorName} · {poll.totalVotes} vote
                          {poll.totalVotes !== 1 ? 's' : ''}
                        </p>
                      </div>

                      <div className="flex items-center gap-2">
                        <span
                          className={cn(
                            'rounded-md px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider',
                            poll.isActive
                              ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                              : 'bg-slate-700 text-slate-400'
                          )}
                        >
                          {poll.isActive ? 'Active' : 'Closed'}
                        </span>
                        {isCreator && poll.isActive && (
                          <button
                            onClick={() => endPoll(poll.id)}
                            className="text-[10px] text-red-400 hover:text-red-300 border border-red-500/30 rounded-md px-2 py-0.5 hover:bg-red-500/10 transition-colors"
                          >
                            End Poll
                          </button>
                        )}
                      </div>
                    </div>

                    {/* Options list */}
                    <div className="space-y-2 pt-1">
                      {poll.options.map((opt) => {
                        const pct =
                          poll.totalVotes > 0
                            ? Math.round((opt.votes / poll.totalVotes) * 100)
                            : 0;

                        return (
                          <div
                            key={opt.id}
                            className="relative overflow-hidden rounded-xl border border-dark-4 bg-dark-3/60 p-3 transition-all"
                          >
                            {/* Animated Background Percentage Fill */}
                            <div
                              className="absolute inset-y-0 left-0 bg-blue-600/20 transition-all duration-300"
                              style={{ width: `${pct}%` }}
                            />

                            <div className="relative flex items-center justify-between z-10">
                              <div className="flex items-center gap-2">
                                {poll.isActive && !hasVoted ? (
                                  <button
                                    onClick={() => votePoll(poll.id, opt.id)}
                                    className="flex h-5 w-5 items-center justify-center rounded-full border border-blue-400 hover:bg-blue-600 text-transparent hover:text-white transition-all text-xs"
                                  >
                                    ✓
                                  </button>
                                ) : hasVoted ? (
                                  <CheckCircle2
                                    size={15}
                                    className="text-blue-400 shrink-0"
                                  />
                                ) : (
                                  <Lock
                                    size={13}
                                    className="text-slate-500 shrink-0"
                                  />
                                )}
                                <span className="text-xs font-medium text-white">
                                  {opt.text}
                                </span>
                              </div>

                              <span className="font-mono text-xs font-bold text-slate-300 ml-2">
                                {pct}% ({opt.votes})
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
