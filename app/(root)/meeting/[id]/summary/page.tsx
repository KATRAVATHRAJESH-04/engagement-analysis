'use client';

import React, { useEffect, useState, useMemo } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  Calendar,
  Clock,
  Users,
  Activity,
  Download,
  ArrowLeft,
  RefreshCw,
  FileText,
  Globe,
  Mic,
  Video,
  CheckCircle2,
  AlertTriangle,
  Sparkles,
  TrendingUp,
  Award,
  ChevronRight,
} from 'lucide-react';
import Loader from '@/components/Loader';
import { StructuredMeetingSummary } from '@/lib/services/meetingSummaryService';
import { cn } from '@/lib/utils';
const LANGUAGE_NAMES: Record<string, string> = {
  en: 'English',
  te: 'Telugu',
  hi: 'Hindi',
  ta: 'Tamil',
  kn: 'Kannada',
};
function getLanguageName(code: string): string {
  return LANGUAGE_NAMES[code.toLowerCase()] || code.toUpperCase();
}

export default function MeetingSummaryPage() {
  const params = useParams();
  const meetingId = params?.id as string;
  const router = useRouter();

  const [summary, setSummary] = useState<StructuredMeetingSummary | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isRetrying, setIsRetrying] = useState(false);
  const [downloadSuccess, setDownloadSuccess] = useState(false);

  const fetchSummary = async (retryCount = 0) => {
    if (!meetingId) return;
    setIsLoading(true);
    setError(null);

    let willRetry = false;
    try {
      const token = typeof window !== 'undefined' ? localStorage.getItem('auth_token') || '' : '';
      const guestId = typeof window !== 'undefined' ? localStorage.getItem('guest_id') || '' : '';

      const headers: Record<string, string> = {};
      if (token) headers['Authorization'] = `Bearer ${token}`;
      if (guestId) headers['x-guest-id'] = guestId;

      const res = await fetch(`/api/meetings/${encodeURIComponent(meetingId)}/summary`, {
        headers,
      });

      const text = await res.text();
      let data: any = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {
        throw new Error(
          res.ok
            ? 'Failed to parse meeting summary from server'
            : `Server error (${res.status}): ${text.slice(0, 100)}`
        );
      }

      if (!res.ok) {
        // If summary is generating and we haven't exhausted retries, keep loading and retry
        if (retryCount < 5 && (res.status === 404 || data?.error === 'Summary not ready')) {
          willRetry = true;
          setTimeout(() => fetchSummary(retryCount + 1), 1500);
          return;
        }
        throw new Error(data?.message || data?.error || 'Failed to load meeting summary');
      }

      if (!data?.summary) {
        throw new Error('Received empty summary data from server');
      }

      setSummary(data.summary);
    } catch (err: any) {
      console.error('Error loading summary:', err);
      setError(err?.message || 'Unable to retrieve summary');
    } finally {
      if (!willRetry) {
        setIsLoading(false);
      }
    }
  };

  useEffect(() => {
    fetchSummary();
  }, [meetingId]);

  const handleRetry = async () => {
    setIsRetrying(true);
    setError(null);
    try {
      const token = typeof window !== 'undefined' ? localStorage.getItem('auth_token') || '' : '';
      const guestId = typeof window !== 'undefined' ? localStorage.getItem('guest_id') || '' : '';

      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (token) headers['Authorization'] = `Bearer ${token}`;
      if (guestId) headers['x-guest-id'] = guestId;

      const res = await fetch(`/api/meetings/${encodeURIComponent(meetingId)}/summary/retry`, {
        method: 'POST',
        headers,
      });

      const text = await res.text();
      let data: any = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {
        throw new Error(`Server returned invalid response (${res.status})`);
      }

      if (!res.ok || !data?.summary) {
        throw new Error(data?.error || data?.message || 'Retry failed');
      }

      setSummary(data.summary);
      setError(null);
    } catch (err: any) {
      setError(err?.message || 'Retry failed');
    } finally {
      setIsRetrying(false);
    }
  };

  const handleDownloadMarkdown = () => {
    if (!summary) return;

    const ov = summary.overview || ({} as any);
    const dp = summary.keyDiscussionPoints || ({ points: [], topicsDetected: [] } as any);
    const eng = summary.engagementOverview || ({} as any);
    const ps = Array.isArray(summary.participantStatistics) ? summary.participantStatistics : [];
    const peList = Array.isArray(summary.participantEngagement) ? summary.participantEngagement : [];
    const lang = summary.languageData || { detectedLanguages: [], preferredLanguages: {}, totalTranscripts: 0, translatedCaptionsCount: 0 };
    const detectedLangs = Array.isArray(lang.detectedLanguages) ? lang.detectedLanguages : [];

    let md = `# FINAL MEETING SUMMARY\n\n`;
    md += `**Meeting ID:** ${ov.meetingId || meetingId}\n`;
    md += `**Title:** ${ov.title || 'Meeting Session'}\n`;
    md += `**Host:** ${ov.hostName || 'Host'}\n`;
    md += `**Date:** ${ov.startedAt ? new Date(ov.startedAt).toLocaleDateString() : 'N/A'}\n`;
    md += `**Duration:** ${ov.durationFormatted || '0 min'} (${ov.durationSeconds || 0} seconds)\n`;
    md += `**Participants:** ${ov.totalParticipants || ps.length}\n\n`;

    md += `---\n\n## MEETING OVERVIEW\n\n${ov.summaryText || 'Meeting session concluded.'}\n\n`;

    md += `---\n\n## KEY DISCUSSION POINTS\n\n`;
    const points = Array.isArray(dp.points) ? dp.points : [];
    if (!dp.hasSufficientData || points.length === 0) {
      md += `${dp.emptyNotice || 'Insufficient conversation data available to generate discussion points.'}\n\n`;
    } else {
      points.forEach((pt: any) => {
        md += `- **[${pt.timestamp || ''}] ${pt.speaker || 'Speaker'} (${pt.category || 'Topic'}):** ${pt.text || ''}\n`;
      });
      md += `\n`;
    }

    md += `---\n\n## PARTICIPANTS & PARTICIPATION STATISTICS\n\n`;
    md += `| Participant | Role | Duration | Speaking Turns | Speaking Time | Mic State | Cam State |\n`;
    md += `|---|---|---|---|---|---|---|\n`;
    ps.forEach((p) => {
      md += `| ${p.username || 'User'} | ${p.isHost ? 'Host' : 'Participant'} | ${p.durationFormatted || '0 min'} | ${p.speakingTurns || 0} | ${p.speakingDurationFormatted || '0s'} | ${p.micMuted ? 'Muted' : 'Unmuted'} | ${p.camOff ? 'Off' : 'On'} |\n`;
    });
    md += `\n`;

    md += `---\n\n## ENGAGEMENT OVERVIEW\n\n`;
    if (!eng.isAvailable || eng.overallScore === null || eng.overallScore === undefined) {
      md += `${eng.unavailableNotice || 'Engagement data unavailable.'}\n\n`;
    } else {
      md += `- **Overall Engagement Score:** ${eng.overallScore}%\n`;
      md += `- **Overall Engagement Level:** ${eng.overallLevel || 'Normal'}\n`;
      md += `- **Average Focus:** ${eng.averageFocus || 'Normal'}\n`;
      md += `- **Average Participation:** ${eng.averageParticipation || 'Normal'}\n`;
      md += `- **Total Inference Snapshots:** ${eng.totalSnapshots || 0}\n\n`;
    }

    md += `---\n\n## PARTICIPANT ENGAGEMENT STATISTICS\n\n`;
    md += `| Participant | Engagement Score | Focus Level | Participation Level |\n`;
    md += `|---|---|---|---|\n`;
    peList.forEach((pe) => {
      if (!pe.hasData || pe.engagementScore === null || pe.engagementScore === undefined) {
        md += `| ${pe.username || 'User'} | Insufficient data | Insufficient data | Insufficient data |\n`;
      } else {
        md += `| ${pe.username} | ${pe.engagementScore}% (${pe.engagementLevel || 'Normal'}) | ${pe.focusLevel || 'Normal'} | ${pe.participationLevel || 'Normal'} |\n`;
      }
    });
    md += `\n`;

    md += `---\n\n## LANGUAGE / CAPTION INFORMATION\n\n`;
    md += `- **Languages Detected:** ${detectedLangs.length > 0 ? detectedLangs.map((l: string) => getLanguageName(l)).join(', ') : 'None'}\n`;
    md += `- **Total Transcripts Captured:** ${lang.totalTranscripts || 0}\n`;
    md += `- **Translated Captions Processed:** ${lang.translatedCaptionsCount || 0}\n\n`;

    md += `---\n\n**Generated At:** ${summary.generatedAt ? new Date(summary.generatedAt).toLocaleString() : new Date().toLocaleString()}\n`;

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Meeting_Summary_${ov.meetingId || meetingId}_${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);

    setDownloadSuccess(true);
    setTimeout(() => setDownloadSuccess(false), 3000);
  };

  if (isLoading) {
    return (
      <div className="flex h-screen w-full flex-col items-center justify-center bg-dark-2 text-white gap-3">
        <Loader />
        <p className="text-sm text-slate-400">Loading meeting summary...</p>
      </div>
    );
  }

  if (error || !summary) {
    return (
      <main className="flex min-h-screen w-full flex-col items-center justify-center bg-dark-2 p-6 text-white">
        <div className="w-full max-w-lg rounded-3xl border border-red-500/30 bg-dark-1/90 p-8 text-center shadow-2xl backdrop-blur-md">
          <AlertTriangle className="mx-auto h-12 w-12 text-amber-400 mb-4" />
          <h2 className="text-xl font-bold text-white mb-2">Summary Unavailable</h2>
          <p className="text-xs text-slate-300 mb-6 leading-relaxed">
            {error || 'Meeting ended successfully, but the summary could not be retrieved.'}
          </p>
          <div className="flex flex-col sm:flex-row items-center justify-center gap-3">
            <button
              onClick={handleRetry}
              disabled={isRetrying}
              className="flex items-center justify-center gap-2 w-full sm:w-auto rounded-2xl bg-blue-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-blue-500 transition shadow-lg shadow-blue-500/20 disabled:opacity-50 cursor-pointer"
            >
              <RefreshCw size={14} className={isRetrying ? 'animate-spin' : ''} />
              <span>{isRetrying ? 'Retrying...' : 'Retry Summary Generation'}</span>
            </button>
            <button
              onClick={() => router.push('/')}
              className="flex items-center justify-center gap-2 w-full sm:w-auto rounded-2xl bg-dark-3 px-5 py-2.5 text-xs font-semibold text-slate-300 hover:bg-dark-4 hover:text-white transition cursor-pointer"
            >
              <ArrowLeft size={14} />
              <span>Return to Home</span>
            </button>
          </div>
        </div>
      </main>
    );
  }

  const overview = summary.overview || ({} as any);
  const keyDiscussionPoints = summary.keyDiscussionPoints || ({ hasSufficientData: false, points: [], topicsDetected: [] } as any);
  const participantStatistics = Array.isArray(summary.participantStatistics) ? summary.participantStatistics : [];
  const engagementOverview = summary.engagementOverview || ({ isAvailable: false } as any);
  const participantEngagement = Array.isArray(summary.participantEngagement) ? summary.participantEngagement : [];
  const trends = summary.trends || ({ isAvailable: false, points: [] } as any);
  const languageData = summary.languageData || ({ detectedLanguages: [], preferredLanguages: {}, totalTranscripts: 0, translatedCaptionsCount: 0 } as any);

  const detectedTopics = Array.isArray(keyDiscussionPoints.topicsDetected) ? keyDiscussionPoints.topicsDetected : [];
  const discussionPointsList = Array.isArray(keyDiscussionPoints.points) ? keyDiscussionPoints.points : [];
  const trendPointsList = Array.isArray(trends.points) ? trends.points : [];
  const detectedLanguagesList = Array.isArray(languageData.detectedLanguages) ? languageData.detectedLanguages : [];

  return (
    <main className="min-h-screen w-full bg-dark-2 text-white px-4 py-8 sm:px-8 lg:px-16">
      <div className="mx-auto max-w-5xl space-y-8">
        {/* Top Header Navigation */}
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-dark-3 pb-6">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <button
                onClick={() => router.push('/')}
                className="flex items-center gap-1 text-xs font-medium text-slate-400 hover:text-white transition cursor-pointer"
              >
                <ArrowLeft size={14} />
                <span>Dashboard</span>
              </button>
              <span className="text-slate-600">/</span>
              <span className="text-xs font-semibold text-blue-400">Post-Meeting Summary</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-white flex items-center gap-2.5">
              <span>FINAL MEETING SUMMARY</span>
              <span className="rounded-full bg-emerald-500/15 text-emerald-400 text-xs px-2.5 py-0.5 border border-emerald-500/30 font-semibold">
                Completed
              </span>
            </h1>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={handleDownloadMarkdown}
              className="flex items-center gap-2 rounded-2xl bg-blue-600 hover:bg-blue-500 text-white px-4 py-2.5 text-xs font-semibold shadow-lg shadow-blue-500/20 transition cursor-pointer"
            >
              {downloadSuccess ? <CheckCircle2 size={16} className="text-emerald-300" /> : <Download size={16} />}
              <span>{downloadSuccess ? 'Downloaded!' : 'Download Summary'}</span>
            </button>
            <button
              onClick={() => router.push('/')}
              className="rounded-2xl border border-dark-3 bg-dark-1/80 hover:bg-dark-3 text-slate-300 hover:text-white px-4 py-2.5 text-xs font-semibold transition cursor-pointer"
            >
              Exit
            </button>
          </div>
        </div>

        {/* Meeting Overview Meta Banner */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="rounded-2xl border border-dark-3 bg-dark-1/90 p-4 shadow-md backdrop-blur-sm">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Meeting</span>
            <p className="text-sm font-bold text-white mt-1 truncate" title={overview.title}>
              {overview.title}
            </p>
            <span className="text-[10px] text-slate-500 font-mono mt-0.5 block truncate">
              ID: {overview.meetingId}
            </span>
          </div>

          <div className="rounded-2xl border border-dark-3 bg-dark-1/90 p-4 shadow-md backdrop-blur-sm">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Date</span>
            <p className="text-sm font-bold text-white mt-1 flex items-center gap-1.5">
              <Calendar size={14} className="text-blue-400" />
              <span>{new Date(overview.startedAt).toLocaleDateString('en-US', { day: 'numeric', month: 'short', year: 'numeric' })}</span>
            </p>
            <span className="text-[10px] text-slate-400 mt-0.5 block">
              {new Date(overview.startedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
          </div>

          <div className="rounded-2xl border border-dark-3 bg-dark-1/90 p-4 shadow-md backdrop-blur-sm">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Duration</span>
            <p className="text-sm font-bold text-white mt-1 flex items-center gap-1.5">
              <Clock size={14} className="text-emerald-400" />
              <span>{overview.durationFormatted}</span>
            </p>
            <span className="text-[10px] text-slate-400 mt-0.5 block">
              {overview.durationSeconds}s total
            </span>
          </div>

          <div className="rounded-2xl border border-dark-3 bg-dark-1/90 p-4 shadow-md backdrop-blur-sm">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">Participants</span>
            <p className="text-sm font-bold text-white mt-1 flex items-center gap-1.5">
              <Users size={14} className="text-purple-400" />
              <span>{overview.totalParticipants}</span>
            </p>
            <span className="text-[10px] text-slate-400 mt-0.5 block truncate">
              Host: {overview.hostName}
            </span>
          </div>
        </div>

        {/* SECTION 1: MEETING OVERVIEW */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-3">
          <div className="flex items-center gap-2 border-b border-dark-3 pb-3">
            <FileText size={18} className="text-blue-400" />
            <h2 className="text-base font-bold text-white uppercase tracking-wide">MEETING OVERVIEW</h2>
          </div>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
            {overview.summaryText}
          </p>
        </section>

        {/* SECTION 2: KEY DISCUSSION POINTS */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-4">
          <div className="flex items-center justify-between border-b border-dark-3 pb-3">
            <div className="flex items-center gap-2">
              <Sparkles size={18} className="text-emerald-400" />
              <h2 className="text-base font-bold text-white uppercase tracking-wide">KEY DISCUSSION POINTS</h2>
            </div>
            {detectedTopics.length > 0 && (
              <div className="flex items-center gap-1.5 flex-wrap">
                {detectedTopics.map((topic, i) => (
                  <span key={i} className="rounded-md bg-blue-950/80 border border-blue-800/60 px-2 py-0.5 text-[10px] font-semibold text-blue-300">
                    #{topic}
                  </span>
                ))}
              </div>
            )}
          </div>

          {!keyDiscussionPoints.hasSufficientData || discussionPointsList.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-dark-3 p-6 text-center text-slate-400 text-xs">
              <p>{keyDiscussionPoints.emptyNotice || 'Insufficient conversation data available to generate discussion points.'}</p>
            </div>
          ) : (
            <div className="space-y-2.5">
              {discussionPointsList.map((point) => (
                <div
                  key={point.id}
                  className="rounded-2xl border border-dark-3/70 bg-dark-2/60 p-4 transition-all hover:border-dark-3"
                >
                  <div className="flex items-center justify-between mb-1.5">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-white text-xs">{point.speaker}</span>
                      <span className="text-[10px] text-slate-400 font-mono">{point.timestamp}</span>
                    </div>
                    {point.category && (
                      <span
                        className={cn(
                          'rounded-md px-2 py-0.5 text-[10px] font-bold uppercase',
                          point.category === 'Decision'
                            ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                            : point.category === 'Action'
                            ? 'bg-amber-500/15 text-amber-400 border border-amber-500/30'
                            : 'bg-blue-500/15 text-blue-400 border border-blue-500/30'
                        )}
                      >
                        {point.category}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{point.text}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* SECTION 3: PARTICIPANTS & PARTICIPATION STATISTICS */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-4">
          <div className="flex items-center justify-between border-b border-dark-3 pb-3">
            <div className="flex items-center gap-2">
              <Users size={18} className="text-purple-400" />
              <h2 className="text-base font-bold text-white uppercase tracking-wide">PARTICIPANTS & STATISTICS</h2>
            </div>
            <span className="text-xs text-slate-400">{participantStatistics.length} Attendees</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-dark-3 text-[11px] font-semibold text-slate-400 uppercase">
                  <th className="py-3 px-3">Participant</th>
                  <th className="py-3 px-3">Role</th>
                  <th className="py-3 px-3">Duration</th>
                  <th className="py-3 px-3">Speaking Turns</th>
                  <th className="py-3 px-3">Speaking Duration</th>
                  <th className="py-3 px-3">Devices</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-dark-3/60">
                {participantStatistics.map((p) => (
                  <tr key={p.userId} className="hover:bg-dark-2/40 transition">
                    <td className="py-3 px-3 font-semibold text-white">
                      <div className="flex items-center gap-2">
                        <div className="flex h-7 w-7 items-center justify-center rounded-full bg-blue-600 text-[11px] font-bold text-white">
                          {p.username.charAt(0).toUpperCase()}
                        </div>
                        <span>{p.username}</span>
                      </div>
                    </td>
                    <td className="py-3 px-3">
                      <span
                        className={cn(
                          'rounded-md px-2 py-0.5 text-[10px] font-semibold',
                          p.isHost
                            ? 'bg-blue-500/15 text-blue-400 border border-blue-500/30'
                            : 'bg-dark-3 text-slate-300'
                        )}
                      >
                        {p.isHost ? 'Host' : 'Participant'}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-slate-300">{p.durationFormatted}</td>
                    <td className="py-3 px-3 text-slate-300">{p.speakingTurns} turns</td>
                    <td className="py-3 px-3 text-slate-300">{p.speakingDurationFormatted}</td>
                    <td className="py-3 px-3 text-slate-400">
                      <div className="flex items-center gap-2">
                        <Mic size={14} className={p.micMuted ? 'text-red-400' : 'text-emerald-400'} />
                        <Video size={14} className={p.camOff ? 'text-red-400' : 'text-emerald-400'} />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* SECTION 4 & 5: ENGAGEMENT OVERVIEW & PARTICIPANT ENGAGEMENT */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-6">
          <div className="flex items-center justify-between border-b border-dark-3 pb-3">
            <div className="flex items-center gap-2">
              <Activity size={18} className="text-cyan-400" />
              <h2 className="text-base font-bold text-white uppercase tracking-wide">ENGAGEMENT OVERVIEW</h2>
            </div>
            {engagementOverview.isAvailable && (
              <span className="text-[11px] text-slate-400 font-mono">
                {engagementOverview.totalSnapshots} Real Inferences
              </span>
            )}
          </div>

          {!engagementOverview.isAvailable || engagementOverview.overallScore === null ? (
            <div className="rounded-2xl border border-dashed border-dark-3 p-6 text-center text-slate-400 text-xs">
              <p>{engagementOverview.unavailableNotice || 'Engagement data unavailable.'}</p>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div className="rounded-2xl border border-dark-3 bg-dark-2/70 p-5 text-center">
                <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Overall Engagement</span>
                <div className="mt-2 flex items-baseline justify-center gap-1">
                  <span className="text-4xl font-extrabold text-white">{engagementOverview.overallScore}%</span>
                </div>
                <span className="mt-2 inline-block rounded-md bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-[10px] font-bold text-cyan-400 uppercase">
                  {engagementOverview.overallLevel || 'Normal'}
                </span>
              </div>

              <div className="rounded-2xl border border-dark-3 bg-dark-2/70 p-5 text-center">
                <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Average Focus</span>
                <div className="mt-2">
                  <span className="text-2xl font-bold text-white">{engagementOverview.averageFocus || 'Normal'}</span>
                </div>
                <span className="text-[10px] text-slate-500 block mt-2">Visual & Head Pose Attention</span>
              </div>

              <div className="rounded-2xl border border-dark-3 bg-dark-2/70 p-5 text-center">
                <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Average Participation</span>
                <div className="mt-2">
                  <span className="text-2xl font-bold text-white">{engagementOverview.averageParticipation || 'Normal'}</span>
                </div>
                <span className="text-[10px] text-slate-500 block mt-2">Interaction & Turn Consistency</span>
              </div>
            </div>
          )}

          {/* PARTICIPANT ENGAGEMENT STATISTICS TABLE */}
          <div className="pt-2 space-y-3">
            <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
              Participant Engagement Breakdown
            </h3>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-dark-3 text-[11px] font-semibold text-slate-400 uppercase">
                    <th className="py-2.5 px-3">Participant</th>
                    <th className="py-2.5 px-3">Engagement Score</th>
                    <th className="py-2.5 px-3">Focus Level</th>
                    <th className="py-2.5 px-3">Participation Level</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-dark-3/60">
                  {participantEngagement.map((pe) => (
                    <tr key={pe.userId} className="hover:bg-dark-2/40 transition">
                      <td className="py-3 px-3 font-semibold text-white">{pe.username}</td>
                      <td className="py-3 px-3">
                        {!pe.hasData || pe.engagementScore === null ? (
                          <span className="text-slate-500 italic">Insufficient data</span>
                        ) : (
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-white">{pe.engagementScore}%</span>
                            <span className="rounded bg-dark-3 px-1.5 py-0.5 text-[10px] text-slate-300">
                              {pe.engagementLevel}
                            </span>
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-3 text-slate-300">
                        {!pe.hasData ? <span className="text-slate-500 italic">Insufficient data</span> : pe.focusLevel}
                      </td>
                      <td className="py-3 px-3 text-slate-300">
                        {!pe.hasData ? <span className="text-slate-500 italic">Insufficient data</span> : pe.participationLevel}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* SECTION 6: FOCUS / PARTICIPATION TRENDS */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-4">
          <div className="flex items-center justify-between border-b border-dark-3 pb-3">
            <div className="flex items-center gap-2">
              <TrendingUp size={18} className="text-blue-400" />
              <h2 className="text-base font-bold text-white uppercase tracking-wide">FOCUS / PARTICIPATION TRENDS</h2>
            </div>
            {trends.isAvailable && (
              <span className="text-xs text-slate-400">{trendPointsList.length} Time Intervals</span>
            )}
          </div>

          {!trends.isAvailable || trendPointsList.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-dark-3 p-6 text-center text-slate-400 text-xs">
              <p>{trends.unavailableNotice || 'Trend data unavailable.'}</p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Native Responsive SVG Time-Series Chart */}
              <div className="w-full h-56 rounded-2xl bg-dark-2/80 p-4 border border-dark-3/60 relative flex flex-col justify-between">
                <div className="flex items-center justify-between text-[11px] text-slate-400 mb-2">
                  <span>Score (0% - 100%)</span>
                  <span>Timeline</span>
                </div>

                <div className="relative flex-1 w-full">
                  <svg className="w-full h-full overflow-visible" viewBox="0 0 600 150" preserveAspectRatio="none">
                    <defs>
                      <linearGradient id="engagementGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#3b82f6" stopOpacity="0.4" />
                        <stop offset="100%" stopColor="#3b82f6" stopOpacity="0.0" />
                      </linearGradient>
                    </defs>

                    {/* Horizontal Grid lines */}
                    {[0, 37.5, 75, 112.5, 150].map((y, idx) => (
                      <line key={idx} x1="0" y1={y} x2="600" y2={y} stroke="#334155" strokeWidth="0.75" strokeDasharray="3 3" />
                    ))}

                    {/* Render Area & Line */}
                    {(() => {
                      const count = trendPointsList.length;
                      if (count <= 1) {
                        const pt = trendPointsList[0];
                        const y = 150 - (pt.engagementScore / 100) * 150;
                        return (
                          <circle cx="300" cy={y} r="5" fill="#60a5fa" stroke="#ffffff" strokeWidth="2" />
                        );
                      }

                      const coordinates = trendPointsList.map((pt, i) => {
                        const x = (i / (count - 1)) * 580 + 10;
                        const y = 150 - (Math.max(0, Math.min(100, pt.engagementScore)) / 100) * 140 - 5;
                        return { x, y, score: pt.engagementScore, label: pt.timeLabel };
                      });

                      const pathD = coordinates.reduce(
                        (acc, p, idx) => (idx === 0 ? `M ${p.x},${p.y}` : `${acc} L ${p.x},${p.y}`),
                        ''
                      );

                      const areaD = `${pathD} L ${coordinates[coordinates.length - 1].x},150 L ${coordinates[0].x},150 Z`;

                      return (
                        <>
                          <path d={areaD} fill="url(#engagementGradient)" />
                          <path d={pathD} fill="none" stroke="#3b82f6" strokeWidth="3" strokeLinecap="round" />
                          {coordinates.map((p, idx) => (
                            <g key={idx}>
                              <circle cx={p.x} cy={p.y} r="4" fill="#3b82f6" stroke="#ffffff" strokeWidth="2" />
                              <text x={p.x} y={Math.max(12, p.y - 8)} textAnchor="middle" fill="#93c5fd" fontSize="9" fontWeight="bold">
                                {p.score}%
                              </text>
                            </g>
                          ))}
                        </>
                      );
                    })()}
                  </svg>
                </div>

                {/* X-axis minute labels */}
                <div className="flex justify-between items-center text-[10px] text-slate-400 pt-2 border-t border-dark-3/60 mt-1">
                  {trendPointsList.map((p, idx) => (
                    <span key={idx}>{p.timeLabel}</span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>

        {/* SECTION 7: LANGUAGE BARRIER INFORMATION */}
        <section className="rounded-3xl border border-dark-3 bg-dark-1/90 p-6 sm:p-8 shadow-xl backdrop-blur-md space-y-4">
          <div className="flex items-center gap-2 border-b border-dark-3 pb-3">
            <Globe size={18} className="text-emerald-400" />
            <h2 className="text-base font-bold text-white uppercase tracking-wide">LANGUAGE / CAPTION INFORMATION</h2>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="rounded-2xl border border-dark-3 bg-dark-2/60 p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase">Languages Detected</span>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {detectedLanguagesList.length > 0 ? (
                  detectedLanguagesList.map((code) => (
                    <span key={code} className="rounded-md bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-xs font-semibold text-emerald-300">
                      🌐 {getLanguageName(code)}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-slate-500 italic">No spoken language detected</span>
                )}
              </div>
            </div>

            <div className="rounded-2xl border border-dark-3 bg-dark-2/60 p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase">Transcripts Captured</span>
              <p className="text-xl font-bold text-white mt-1">{languageData.totalTranscripts}</p>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Whisper STT processed segments</span>
            </div>

            <div className="rounded-2xl border border-dark-3 bg-dark-2/60 p-4">
              <span className="text-[11px] font-semibold text-slate-400 uppercase">Translated Captions</span>
              <p className="text-xl font-bold text-white mt-1">{languageData.translatedCaptionsCount}</p>
              <span className="text-[10px] text-slate-500 mt-0.5 block">Gemini AI translated captions</span>
            </div>
          </div>
        </section>

        {/* Footer Generated At & Action Bar */}
        <div className="flex flex-col sm:flex-row items-center justify-between gap-4 border-t border-dark-3 pt-6 pb-12 text-xs text-slate-400">
          <div>
            <span>Generated at: </span>
            <span className="font-semibold text-slate-300">
              {new Date(summary.generatedAt).toLocaleString()}
            </span>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={handleDownloadMarkdown}
              className="flex items-center gap-1.5 text-blue-400 hover:text-blue-300 font-semibold cursor-pointer"
            >
              <Download size={14} />
              <span>Export Summary</span>
            </button>
            <span>•</span>
            <button
              onClick={() => router.push('/')}
              className="text-slate-400 hover:text-white transition cursor-pointer"
            >
              Back to Dashboard
            </button>
          </div>
        </div>
      </div>
    </main>
  );
}
