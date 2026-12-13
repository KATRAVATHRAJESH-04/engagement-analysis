'use client';

import { useState, useEffect, useRef } from 'react';
import {
  getAllRecordingsMeta,
  getRecordingById,
  deleteRecording,
  formatBytes,
  formatDuration,
  RecordingMeta,
} from '@/lib/recording-store';
import { Trash2, Play, Download, Video, X, AlertCircle } from 'lucide-react';

export default function RecordingsPage() {
  const [recordings, setRecordings] = useState<RecordingMeta[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [playingUrl, setPlayingUrl] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const loadRecordings = async () => {
    setIsLoading(true);
    try {
      const metas = await getAllRecordingsMeta();
      setRecordings(metas);
    } catch (err) {
      console.error('Failed to load recordings:', err);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    loadRecordings();
  }, []);

  // Revoke object URL on modal close / unmount
  useEffect(() => {
    return () => {
      if (playingUrl) URL.revokeObjectURL(playingUrl);
    };
  }, [playingUrl]);

  const handlePlay = async (id: string) => {
    try {
      const recording = await getRecordingById(id);
      if (!recording) return;

      if (playingUrl) URL.revokeObjectURL(playingUrl);
      const url = URL.createObjectURL(recording.blob);
      setPlayingUrl(url);
      setPlayingId(id);

      // Auto-play after a tick so videoRef is rendered
      setTimeout(() => {
        videoRef.current?.play();
      }, 100);
    } catch (err) {
      console.error('Failed to load recording for playback:', err);
    }
  };

  const handleClosePlayer = () => {
    videoRef.current?.pause();
    if (playingUrl) URL.revokeObjectURL(playingUrl);
    setPlayingUrl(null);
    setPlayingId(null);
  };

  const handleDownload = async (id: string, title: string) => {
    try {
      const recording = await getRecordingById(id);
      if (!recording) return;
      const url = URL.createObjectURL(recording.blob);
      const a = document.createElement('a');
      a.href = url;
      const ext = recording.mimeType.includes('mp4') ? 'mp4' : 'webm';
      a.download = `${title.replace(/[^a-z0-9]/gi, '_')}.${ext}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Failed to download recording:', err);
    }
  };

  const handleDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await deleteRecording(id);
      setRecordings((prev) => prev.filter((r) => r.id !== id));
      if (playingId === id) handleClosePlayer();
    } catch (err) {
      console.error('Failed to delete recording:', err);
    } finally {
      setDeletingId(null);
    }
  };

  const playingRecording = recordings.find((r) => r.id === playingId);

  return (
    <section className="flex size-full flex-col gap-8 text-white">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold">Meeting Recordings</h1>
          <p className="text-sm text-slate-400 mt-1">
            Stored locally in your browser — available until you clear site data.
          </p>
        </div>
        {recordings.length > 0 && (
          <span className="rounded-full bg-dark-3 px-3 py-1 text-sm text-slate-300">
            {recordings.length} recording{recordings.length !== 1 ? 's' : ''}
          </span>
        )}
      </div>

      {/* ── Video Player Modal ── */}
      {playingUrl && playingRecording && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4">
          <div className="relative w-full max-w-4xl rounded-2xl overflow-hidden border border-dark-3 bg-dark-1 shadow-2xl">
            {/* Header */}
            <div className="flex items-center justify-between px-5 py-3 border-b border-dark-3">
              <div>
                <p className="font-semibold text-white">{playingRecording.title}</p>
                <p className="text-xs text-slate-400">
                  {new Date(playingRecording.startedAt).toLocaleString('en-IN', {
                    day: '2-digit', month: 'short', year: 'numeric',
                    hour: '2-digit', minute: '2-digit',
                  })}
                  {' · '}
                  {formatDuration(playingRecording.durationSeconds)}
                  {' · '}
                  {formatBytes(playingRecording.sizeBytes)}
                </p>
              </div>
              <div className="flex items-center gap-3">
                <button
                  onClick={() => handleDownload(playingRecording.id, playingRecording.title)}
                  className="flex items-center gap-1.5 rounded-lg bg-blue-1 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-600 transition-colors"
                >
                  <Download size={13} />
                  Download
                </button>
                <button
                  onClick={handleClosePlayer}
                  className="flex h-8 w-8 items-center justify-center rounded-lg bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            {/* Video */}
            <video
              ref={videoRef}
              src={playingUrl}
              controls
              className="w-full max-h-[65vh] bg-black"
            />
          </div>
        </div>
      )}

      {/* ── Content ── */}
      {isLoading ? (
        <div className="flex flex-1 items-center justify-center">
          <div className="flex flex-col items-center gap-3 text-slate-400">
            <div className="h-8 w-8 animate-spin rounded-full border-2 border-blue-1 border-t-transparent" />
            <span className="text-sm">Loading recordings…</span>
          </div>
        </div>
      ) : recordings.length === 0 ? (
        /* Empty state */
        <div className="flex flex-1 flex-col items-center justify-center gap-4 text-slate-400">
          <div className="flex h-20 w-20 items-center justify-center rounded-full bg-dark-3">
            <Video size={36} className="text-slate-500" />
          </div>
          <div className="text-center">
            <p className="text-xl font-semibold text-white">No recordings yet</p>
            <p className="text-sm mt-1">
              Start a meeting and click the{' '}
              <span className="font-medium text-red-400">● Record</span> button to capture it.
            </p>
          </div>
          <div className="mt-2 rounded-xl border border-dark-3 bg-dark-1/60 px-5 py-4 text-sm max-w-sm text-center">
            <AlertCircle size={14} className="inline mr-1.5 text-blue-400" />
            Recordings are saved locally in your browser using IndexedDB and can be played back or downloaded anytime.
          </div>
        </div>
      ) : (
        /* Recordings grid */
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 xl:grid-cols-3">
          {recordings.map((rec) => {
            const date = new Date(rec.startedAt);
            const isDeleting = deletingId === rec.id;

            return (
              <div
                key={rec.id}
                className="group relative flex flex-col overflow-hidden rounded-2xl border border-dark-3 bg-dark-1 shadow-md transition-all hover:border-blue-1/50 hover:shadow-blue-900/20 hover:shadow-lg"
              >
                {/* Thumbnail / Preview area */}
                <div className="relative flex h-40 items-center justify-center bg-gradient-to-br from-dark-2 to-dark-3">
                  <div className="flex flex-col items-center gap-2 text-slate-500">
                    <Video size={40} />
                    <span className="text-xs">{rec.mimeType.split('/')[1]?.toUpperCase() || 'VIDEO'}</span>
                  </div>
                  {/* Duration badge */}
                  <span className="absolute bottom-2 right-2 rounded-md bg-black/70 px-2 py-0.5 text-xs font-mono text-white">
                    {formatDuration(rec.durationSeconds)}
                  </span>
                  {/* Play overlay */}
                  <button
                    onClick={() => handlePlay(rec.id)}
                    className="absolute inset-0 flex items-center justify-center bg-black/0 opacity-0 transition-all group-hover:bg-black/40 group-hover:opacity-100"
                  >
                    <div className="flex h-14 w-14 items-center justify-center rounded-full bg-white/20 backdrop-blur-sm transition-transform hover:scale-110">
                      <Play size={24} className="text-white ml-1" fill="white" />
                    </div>
                  </button>
                </div>

                {/* Info */}
                <div className="flex flex-1 flex-col gap-3 p-4">
                  <div>
                    <p className="font-semibold text-white leading-snug line-clamp-1">
                      {rec.title}
                    </p>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {date.toLocaleString('en-IN', {
                        day: '2-digit', month: 'short', year: 'numeric',
                        hour: '2-digit', minute: '2-digit',
                      })}
                    </p>
                  </div>

                  <div className="flex items-center gap-2 text-xs text-slate-500">
                    <span className="rounded bg-dark-3 px-2 py-0.5">
                      {formatBytes(rec.sizeBytes)}
                    </span>
                    <span className="rounded bg-dark-3 px-2 py-0.5">
                      {formatDuration(rec.durationSeconds)}
                    </span>
                  </div>

                  {/* Actions */}
                  <div className="flex items-center gap-2 pt-1">
                    <button
                      onClick={() => handlePlay(rec.id)}
                      className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-blue-1 px-3 py-2 text-sm font-semibold text-white hover:bg-blue-600 transition-colors"
                    >
                      <Play size={14} fill="white" />
                      Play
                    </button>
                    <button
                      onClick={() => handleDownload(rec.id, rec.title)}
                      className="flex h-9 w-9 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-white hover:bg-dark-4 transition-colors"
                      title="Download"
                    >
                      <Download size={15} />
                    </button>
                    <button
                      onClick={() => handleDelete(rec.id)}
                      disabled={isDeleting}
                      className="flex h-9 w-9 items-center justify-center rounded-xl bg-dark-3 text-slate-400 hover:text-red-400 hover:bg-red-500/10 transition-colors disabled:opacity-50"
                      title="Delete recording"
                    >
                      {isDeleting ? (
                        <div className="h-3.5 w-3.5 animate-spin rounded-full border border-red-400 border-t-transparent" />
                      ) : (
                        <Trash2 size={15} />
                      )}
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
