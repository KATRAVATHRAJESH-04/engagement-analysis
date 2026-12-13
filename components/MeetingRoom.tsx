import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { useRouter, useSearchParams, useParams } from 'next/navigation';
import {
  Users,
  LayoutList,
  Circle,
  FileText,
  Download,
  X,
  MessageSquare,
  Palette,
  Info,
  Zap,
  BarChart3,
  Sparkles,
  DollarSign,
  Activity,
  PhoneOff,
  Captions,
} from 'lucide-react';
import { useToast } from './ui/use-toast';
import GlobalBusinessHUD from './GlobalBusinessHUD';
import MeetingSummaryModal from './MeetingSummaryModal';
import CatchMeUpModal from './CatchMeUpModal';
import MeetingPollsModal from './MeetingPollsModal';
import EngagementPanel from './EngagementPanel';
import { LiveCaptions } from './LiveCaptions';
import { useWebRTC, RemotePeer } from '@/providers/WebRTCContext';
import { useGuestUser } from '@/hooks/useGuestUser';
import { useRecording } from '@/hooks/useRecording';
import { useEngagement } from '@/hooks/useEngagement';
import { useLanguageBarrier } from '@/hooks/useLanguageBarrier';
import { SUPPORTED_LANGUAGES } from '@/constants/languages';
import { formatDuration } from '@/lib/recording-store';
import { ParticipantPrediction } from '@/types/engagement';

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from './ui/dropdown-menu';
import Loader from './Loader';
import CallControls from './CallControls';
import CallParticipantsList from './CallParticipantsList';
import VideoTile from './VideoTile';
import MeetingChat from './MeetingChat';
import WhiteboardModal from './WhiteboardModal';
import MeetingInfoModal from './MeetingInfoModal';
import ReactionsOverlay from './ReactionsOverlay';
import { cn } from '@/lib/utils';

type CallLayoutType = 'grid' | 'speaker-left' | 'speaker-right';

export interface TranscriptItem {
  speakerName: string;
  originalText: string;
  translatedText: string;
  sourceLanguage: string;
  targetLanguage: string;
  timestamp: string;
}

interface RemoteParticipantTileProps {
  peer: RemotePeer;
  isSpeaking: boolean;
  isHandRaised: boolean;
  isPinned: boolean;
  onTogglePin: (peerId: string) => void;
  prediction?: ParticipantPrediction;
}

const RemoteParticipantTile = React.memo(({
  peer,
  isSpeaking,
  isHandRaised,
  isPinned,
  onTogglePin,
  prediction,
}: RemoteParticipantTileProps) => {
  const handlePin = useCallback(() => {
    onTogglePin(peer.peerId);
  }, [onTogglePin, peer.peerId]);

  return (
    <VideoTile
      stream={peer.stream}
      username={peer.username}
      isMicMuted={peer.isMicMuted}
      isCamOff={peer.isCamOff}
      isSpeaking={isSpeaking}
      isHandRaised={isHandRaised}
      isPinned={isPinned}
      isHost={peer.isHost}
      onTogglePin={handlePin}
      className="h-full w-full aspect-video max-h-[calc(100vh-140px)] transition-all duration-300"
      engagementScore={prediction?.engagementScore}
      engagementLevel={prediction?.engagementLevel}
      engagementStatus={prediction?.status}
    />
  );
});
RemoteParticipantTile.displayName = 'RemoteParticipantTile';

const MeetingRoom = () => {
  const searchParams = useSearchParams();
  const isPersonalRoom = !!searchParams.get('personal');
  const router = useRouter();
  const [layout, setLayout] = useState<CallLayoutType>('grid');
  const [showParticipants, setShowParticipants] = useState(false);
  const [showTranscript, setShowTranscript] = useState(false);
  const [showChat, setShowChat] = useState(false);
  const [showWhiteboard, setShowWhiteboard] = useState(false);
  const [showInfoModal, setShowInfoModal] = useState(false);
  const [showSummaryModal, setShowSummaryModal] = useState(false);
  const [showCatchMeUpModal, setShowCatchMeUpModal] = useState(false);
  const [showPollsModal, setShowPollsModal] = useState(false);
  const [showBusinessHUD, setShowBusinessHUD] = useState(false);
  const [showEngagement, setShowEngagement] = useState(false);

  const {
    callingState,
    localStream,
    remotePeers,
    isMicMuted,
    isCamOff,
    activeSpeakerId,
    roomId,
    unreadChatCount,
    raisedHands,
    pinnedSpeakerId,
    setPinnedSpeakerId,
    kickedNotice,
    polls,
    localPeerId,
    isHost,
    endMeeting,
    leaveRoom,
  } = useWebRTC();
  const { user } = useGuestUser();
  const { toast } = useToast();

  // Host Meeting Finalization State
  const [showEndConfirmModal, setShowEndConfirmModal] = useState(false);
  const [endingStage, setEndingStage] = useState<string | null>(null);

  const [transcripts, setTranscripts] = useState<TranscriptItem[]>([]);

  // Real-Time Multimodal Engagement Analysis
  const myParticipantId = localPeerId || user.id;
  const engagement = useEngagement({
    roomId,
    userId: myParticipantId,
    username: user.username,
    stream: localStream,
    isMicMuted,
    isCamOff,
  });

  // Recording
  const { isRecording, recordingDuration, startRecording, stopRecording, error: recordingError } = useRecording({
    stream: localStream,
    meetingId: roomId || 'unknown',
    meetingTitle: `Meeting — ${new Date().toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })}`,
  });

  const params = useParams();
  const effectiveRoomId = (roomId || (params?.id as string) || '').trim();

  // Multilingual Speech AI Language Barrier
  const {
    isCaptionsEnabled,
    targetLanguage,
    speakingLanguage,
    activeCaptions,
    isRecording: isCaptionsRecording,
    toggleCaptions,
    changeTargetLanguage,
    changeSpeakingLanguage,
  } = useLanguageBarrier({
    meetingId: effectiveRoomId,
    localStream,
    participantId: myParticipantId,
    participantName: user.username,
    isMicMuted,
  });

  // Show recording error as toast-like notification
  const [showRecordingError, setShowRecordingError] = useState(false);
  useEffect(() => {
    if (recordingError) {
      setShowRecordingError(true);
      setTimeout(() => setShowRecordingError(false), 4000);
    }
  }, [recordingError]);

  const handleToggleRecording = async () => {
    if (isRecording) {
      await stopRecording();
    } else {
      startRecording();
    }
  };


  // Local transcript state update — backend audioHandler authoritatively persists transcripts
  const handleNewTranscript = useCallback((item: TranscriptItem) => {
    setTranscripts((prev) => [...prev, item]);
  }, []);

  // Automatically sync incoming live captions into the meeting transcript list
  useEffect(() => {
    if (activeCaptions.length > 0) {
      const latest = activeCaptions[activeCaptions.length - 1];
      setTranscripts((prev) => {
        if (prev.some((t) => t.timestamp === latest.timestamp && t.speakerName === latest.speakerName)) {
          return prev;
        }
        return [
          ...prev,
          {
            speakerName: latest.speakerName,
            originalText: latest.originalText,
            translatedText: latest.translatedText || latest.originalText,
            sourceLanguage: latest.sourceLanguage,
            targetLanguage: latest.targetLanguage || targetLanguage,
            timestamp: latest.timestamp,
          },
        ];
      });
    }
  }, [activeCaptions, targetLanguage]);

  // Host Meeting Finalization Handler with clean direct navigation to summary
  const handleHostEndMeeting = async () => {
    const targetRoomId = roomId;
    if (!targetRoomId) return;

    try {
      if (isRecording) await stopRecording();

      setEndingStage('Finalizing meeting & generating summary report...');
      const res = await endMeeting();

      if (!res.success) {
        toast({
          title: 'Failed to end meeting',
          description: res.error || 'Only the meeting host can finalize the meeting.',
          variant: 'destructive',
        });
        setEndingStage(null);
        return;
      }

      // Smooth direct navigation to the generated meeting summary
      router.push(`/meeting/${targetRoomId}/summary`);
    } catch (err: any) {
      console.error('Error ending meeting:', err);
      toast({
        title: 'Error ending meeting',
        description: err?.message || 'An unexpected error occurred.',
        variant: 'destructive',
      });
      setEndingStage(null);
    }
  };

  const handleDownloadTranscript = () => {
    if (transcripts.length === 0) return;
    const content = transcripts
      .map(
        (t) =>
          `[${new Date(t.timestamp).toLocaleTimeString()}] ${t.speakerName} (${t.sourceLanguage.toUpperCase()} -> ${t.targetLanguage.toUpperCase()}):\nOriginal: ${t.originalText}\nTranslated: ${t.translatedText}\n`
      )
      .join('\n');

    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `Meeting_Transcript_${roomId || 'yoom'}_${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleTogglePin = useCallback(
    (peerId: string) => {
      setPinnedSpeakerId(pinnedSpeakerId === peerId ? null : peerId);
    },
    [pinnedSpeakerId, setPinnedSpeakerId]
  );

  const handlePinLocal = useCallback(() => {
    handleTogglePin(localPeerId);
  }, [handleTogglePin, localPeerId]);

  // Collect all participants (local user + remote peers)
  const localPred = engagement.participants[myParticipantId];
  const localParticipantTile = useMemo(() => {
    return (
      <VideoTile
        key="local"
        stream={localStream}
        username={user?.username || 'You'}
        isMicMuted={isMicMuted}
        isCamOff={isCamOff}
        isSpeaking={activeSpeakerId === localPeerId}
        isHandRaised={!!raisedHands.get(localPeerId)}
        isPinned={pinnedSpeakerId === localPeerId}
        isHost={isHost}
        onTogglePin={handlePinLocal}
        isLocal
        className="h-full w-full aspect-video max-h-[calc(100vh-140px)] transition-all duration-300"
        engagementScore={localPred?.engagementScore}
        engagementLevel={localPred?.engagementLevel}
        engagementStatus={localPred?.status}
      />
    );
  }, [
    localPred?.engagementScore,
    localPred?.engagementLevel,
    localPred?.status,
    localStream,
    user?.username,
    isMicMuted,
    isCamOff,
    activeSpeakerId,
    localPeerId,
    raisedHands,
    pinnedSpeakerId,
    isHost,
    handlePinLocal,
  ]);

  const remoteTiles = useMemo(() => {
    return remotePeers.map((peer) => (
      <RemoteParticipantTile
        key={peer.peerId}
        peer={peer}
        isSpeaking={activeSpeakerId === peer.peerId}
        isHandRaised={!!raisedHands.get(peer.peerId)}
        isPinned={pinnedSpeakerId === peer.peerId}
        onTogglePin={handleTogglePin}
        prediction={engagement.participants[peer.peerId]}
      />
    ));
  }, [
    remotePeers,
    engagement.participants,
    activeSpeakerId,
    raisedHands,
    pinnedSpeakerId,
    handleTogglePin,
  ]);

  const allTiles = useMemo(() => [localParticipantTile, ...remoteTiles], [localParticipantTile, remoteTiles]);

  if (kickedNotice) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4">
        <div className="w-full max-w-sm rounded-2xl bg-dark-2 border border-dark-3 p-6 text-center shadow-2xl">
          <h3 className="text-base font-bold text-white mb-2">Meeting Ended</h3>
          <p className="text-xs text-slate-300 mb-5 leading-relaxed">{kickedNotice}</p>
          <button
            onClick={() => router.push(`/meeting/${roomId}/summary`)}
            className="w-full py-2.5 rounded-xl bg-blue-1 hover:bg-blue-600 font-semibold text-xs text-white transition-colors"
          >
            View Meeting Summary
          </button>
        </div>
      </div>
    );
  }

  if (callingState !== 'JOINED') return <Loader />;

  // Active or Pinned speaker selection for Speaker views
  const pinnedRemote = remotePeers.find((p) => p.peerId === pinnedSpeakerId);
  const isLocalPinned = pinnedSpeakerId === localPeerId;
  const activeRemote = remotePeers.find((p) => p.peerId === activeSpeakerId);

  const mainSpeakerTile = pinnedRemote ? (
    <VideoTile
      key={pinnedRemote.peerId}
      stream={pinnedRemote.stream}
      username={pinnedRemote.username}
      isMicMuted={pinnedRemote.isMicMuted}
      isCamOff={pinnedRemote.isCamOff}
      isSpeaking={activeSpeakerId === pinnedRemote.peerId}
      isHandRaised={!!raisedHands.get(pinnedRemote.peerId)}
      isPinned
      isHost={pinnedRemote.isHost}
      onTogglePin={() => setPinnedSpeakerId(null)}
      className="h-full w-full aspect-video max-h-[calc(100vh-140px)] shadow-2xl transition-all duration-300"
      engagementScore={engagement.participants[pinnedRemote.peerId]?.engagementScore}
      engagementLevel={engagement.participants[pinnedRemote.peerId]?.engagementLevel}
      engagementStatus={engagement.participants[pinnedRemote.peerId]?.status}
    />
  ) : isLocalPinned ? (
    localParticipantTile
  ) : activeRemote ? (
    <VideoTile
      key={activeRemote.peerId}
      stream={activeRemote.stream}
      username={activeRemote.username}
      isMicMuted={activeRemote.isMicMuted}
      isCamOff={activeRemote.isCamOff}
      isSpeaking
      isHandRaised={!!raisedHands.get(activeRemote.peerId)}
      isPinned={pinnedSpeakerId === activeRemote.peerId}
      isHost={activeRemote.isHost}
      onTogglePin={() =>
        setPinnedSpeakerId(
          pinnedSpeakerId === activeRemote.peerId ? null : activeRemote.peerId
        )
      }
      className="h-full w-full aspect-video max-h-[calc(100vh-140px)] shadow-2xl transition-all duration-300"
      engagementScore={engagement.participants[activeRemote.peerId]?.engagementScore}
      engagementLevel={engagement.participants[activeRemote.peerId]?.engagementLevel}
      engagementStatus={engagement.participants[activeRemote.peerId]?.status}
    />
  ) : (
    localParticipantTile
  );

  const spotlightId = pinnedRemote?.peerId || (isLocalPinned ? user.id : activeRemote?.peerId);
  const sidebarTiles = spotlightId
    ? [
        ...(spotlightId !== user.id ? [localParticipantTile] : []),
        ...remoteTiles.filter((p) => p.key !== spotlightId),
      ]
    : remoteTiles;

  const renderCallLayout = () => {
    switch (layout) {
      case 'grid': {
        const count = allTiles.length;
        const gridColsClass =
          count <= 1
            ? 'grid-cols-1 max-w-5xl'
            : count === 2
            ? 'grid-cols-1 md:grid-cols-2 max-w-6xl'
            : count === 3
            ? 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 max-w-6xl'
            : count === 4
            ? 'grid-cols-2 grid-rows-2 max-w-6xl'
            : count <= 6
            ? 'grid-cols-2 sm:grid-cols-3 max-w-7xl'
            : count <= 9
            ? 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-3 max-w-7xl'
            : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 max-w-7xl';

        return (
          <div
            className={cn(
              'grid h-full w-full gap-3 sm:gap-4 p-2 sm:p-4 auto-rows-fr items-center justify-center transition-all duration-300',
              gridColsClass,
            )}
          >
            {allTiles}
          </div>
        );
      }

      case 'speaker-right':
        return (
          <div className="flex h-full w-full gap-4 p-4">
            <div className="flex flex-col gap-3 w-1/4 max-w-[280px] overflow-y-auto pr-2 custom-scrollbar">
              {sidebarTiles}
            </div>
            <div className="flex-1 flex items-center justify-center">
              {mainSpeakerTile}
            </div>
          </div>
        );

      default: // speaker-left
        return (
          <div className="flex h-full w-full gap-4 p-4">
            <div className="flex-1 flex items-center justify-center">
              {mainSpeakerTile}
            </div>
            <div className="flex-col gap-3 w-1/4 max-w-[280px] overflow-y-auto pl-2 flex custom-scrollbar">
              {sidebarTiles}
            </div>
          </div>
        );
    }
  };

  const isAnyDrawerOpen = showParticipants || showChat || showTranscript || showEngagement;

  return (
    <section className="relative h-screen w-full overflow-hidden bg-dark-2 text-white">
      {/* Top Header Floating Status & Actions */}
      <div className="fixed top-4 left-4 z-40 flex items-center gap-2">
        <button
          onClick={() => setShowCatchMeUpModal(true)}
          className="flex items-center gap-1.5 rounded-full bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/40 px-3 py-1.5 text-xs font-semibold text-amber-300 backdrop-blur-md transition-all shadow-lg shadow-amber-500/10 cursor-pointer"
          title="30-second executive briefing of missed discussion"
        >
          <Zap size={14} className="text-amber-400 fill-amber-400" />
          <span>Catch Me Up</span>
        </button>

        <button
          onClick={() => setShowBusinessHUD((prev) => !prev)}
          className={cn(
            'flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold backdrop-blur-md transition-all shadow-lg cursor-pointer',
            showBusinessHUD
              ? 'bg-blue-600 text-white border-blue-400'
              : 'bg-dark-1/80 hover:bg-dark-3 text-blue-300 border-blue-500/30'
          )}
          title="Toggle Global Business HUD (Currency, Timezone & Pace)"
        >
          <DollarSign size={14} className="text-emerald-400" />
          <span>Global HUD</span>
        </button>

      </div>

      <div className={cn("relative flex h-[calc(100vh-80px)] w-full items-center justify-center transition-all duration-300", isAnyDrawerOpen && "lg:pr-[400px]")}>
        <div className="flex h-full w-full max-w-[1600px] items-center justify-center px-2 sm:px-4">
          {renderCallLayout()}
        </div>

        {/* Participant list sidebar drawer */}
        {showParticipants && (
          <div className="absolute right-4 top-4 bottom-24 z-40">
            <CallParticipantsList onClose={() => setShowParticipants(false)} />
          </div>
        )}

        {/* In-Call Real-Time Chat Drawer */}
        {showChat && (
          <div className="absolute right-4 top-4 bottom-24 z-40">
            <MeetingChat
              onClose={() => setShowChat(false)}
            />
          </div>
        )}

        {/* Live Multilingual Transcript Drawer */}
        {showTranscript && (
          <div className="absolute right-4 top-4 bottom-24 z-40 w-96 max-w-[calc(100vw-32px)] rounded-2xl border border-dark-3 bg-dark-1/95 p-4 shadow-2xl backdrop-blur-xl flex flex-col gap-3 animate-in slide-in-from-right duration-300">
            <div className="flex items-center justify-between border-b border-dark-3 pb-3">
              <div className="flex items-center gap-2">
                <FileText size={18} className="text-blue-400" />
                <h3 className="font-bold text-white text-sm">Meeting Transcript</h3>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setShowSummaryModal(true)}
                  className="flex items-center gap-1 text-xs bg-emerald-600 px-2.5 py-1 rounded-lg hover:bg-emerald-500 transition-colors font-medium text-white shadow-sm"
                  title="Generate AI Executive Minutes of Meeting (MoM)"
                >
                  <Sparkles size={12} />
                  AI MoM
                </button>
                {transcripts.length > 0 && (
                  <button
                    onClick={handleDownloadTranscript}
                    className="flex items-center gap-1 text-xs bg-blue-1 px-2.5 py-1 rounded-lg hover:bg-blue-600 transition-colors font-medium text-white shadow-sm"
                    title="Download entire transcript as .txt"
                  >
                    <Download size={12} />
                    Export
                  </button>
                )}
                <button
                  onClick={() => setShowTranscript(false)}
                  className="p-1 rounded-lg hover:bg-dark-3 text-slate-400 hover:text-white"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto flex flex-col gap-3 pr-1 text-xs">
              {transcripts.length === 0 ? (
                <div className="flex-1 flex flex-col items-center justify-center text-slate-500 gap-2 py-8 text-center">
                  <FileText size={32} className="opacity-40" />
                  <p>No transcript entries yet.</p>
                  <p className="text-[11px] text-slate-600">Speak into your mic to generate real-time translated notes.</p>
                </div>
              ) : (
                transcripts.map((t, idx) => (
                  <div key={idx} className="rounded-xl bg-dark-2/90 p-3 border border-dark-3/60 flex flex-col gap-1.5 shadow-sm">
                    <div className="flex items-center justify-between text-[11px] text-slate-400 border-b border-dark-3/40 pb-1">
                      <span className="font-semibold text-green-300">{t.speakerName}</span>
                      <span className="text-[10px] text-slate-500">{new Date(t.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
                    </div>
                    <div className="text-white text-xs font-medium leading-relaxed">{t.translatedText}</div>
                    {t.originalText !== t.translatedText && (
                      <div className="text-[11px] text-slate-400 italic bg-dark-3/40 p-1.5 rounded border border-dark-4/30">
                        <span className="text-slate-500 font-normal">Original ({t.sourceLanguage.toUpperCase()}): </span>
                        {t.originalText}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {/* Real-Time Multimodal Engagement Panel */}
        {showEngagement && (
          <EngagementPanel
            engagement={engagement}
            onClose={() => setShowEngagement(false)}
            myUserId={myParticipantId}
            participantNames={{
              [myParticipantId]: user?.username || 'You',
              ...remotePeers.reduce((acc, p) => {
                acc[p.peerId] = p.username;
                return acc;
              }, {} as Record<string, string>),
            }}
          />
        )}
      </div>

      {/* Recording error notification */}
      {showRecordingError && recordingError && (
        <div className="fixed top-16 left-1/2 transform -translate-x-1/2 bg-red-700 text-white px-4 py-2 rounded-md z-50 text-sm shadow-lg">
          ⚠️ {recordingError}
        </div>
      )}

      {/* Recording active indicator — top-right badge */}
      {isRecording && (
        <div className="fixed top-4 right-4 z-50 flex items-center gap-2 rounded-full bg-red-600/90 px-3 py-1.5 text-white text-xs font-semibold shadow-lg animate-pulse backdrop-blur-sm">
          <span className="h-2 w-2 rounded-full bg-white" />
          REC {formatDuration(recordingDuration)}
        </div>
      )}

      {/* Video layout and call controls bar */}
      <div className="fixed bottom-0 left-0 right-0 flex h-20 w-full items-center justify-start md:justify-center gap-2 sm:gap-3 bg-dark-1/95 backdrop-blur-md px-3 sm:px-6 border-t border-dark-3 z-50 overflow-x-auto scrollbar-none">
        <CallControls
          isHost={isHost}
          onEndMeeting={() => setShowEndConfirmModal(true)}
          onLeave={async () => {
            if (isRecording) await stopRecording();
            leaveRoom();
            router.push('/');
          }}
        />

        {/* Record Button */}
        <button
          onClick={handleToggleRecording}
          className={cn(
            'cursor-pointer rounded-2xl px-3.5 py-2 flex items-center gap-1.5 transition-all font-medium text-xs',
            isRecording
              ? 'bg-red-600 hover:bg-red-700 animate-pulse'
              : 'bg-[#19232d] hover:bg-[#4c535b]'
          )}
          title={isRecording ? 'Stop Recording' : 'Start Recording'}
        >
          <Circle
            size={13}
            className={cn('text-white', isRecording && 'fill-white')}
          />
          <span className="text-white">
            {isRecording ? formatDuration(recordingDuration) : 'Record'}
          </span>
        </button>

        {/* In-Call Chat Drawer Toggle Button */}
        <button
          onClick={() => {
            setShowChat((prev) => !prev);
            if (showParticipants) setShowParticipants(false);
            if (showTranscript) setShowTranscript(false);
            if (showEngagement) setShowEngagement(false);
          }}
          className={cn(
            'relative cursor-pointer rounded-2xl p-2.5 transition-all',
            showChat ? 'bg-blue-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="In-call chat"
        >
          <MessageSquare size={18} />
          {unreadChatCount > 0 && !showChat && (
            <span className="absolute -top-1 -right-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-blue-500 px-1 text-[10px] font-bold text-white shadow-md">
              {unreadChatCount > 9 ? '9+' : unreadChatCount}
            </span>
          )}
        </button>

        {/* Collaborative Whiteboard Button */}
        <button
          onClick={() => setShowWhiteboard(true)}
          className={cn(
            'cursor-pointer rounded-2xl p-2.5 transition-all',
            showWhiteboard ? 'bg-blue-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="Open collaborative whiteboard"
        >
          <Palette size={18} />
        </button>

        {/* View Transcript Drawer Button */}
        <button
          onClick={() => {
            setShowTranscript((prev) => !prev);
            if (showParticipants) setShowParticipants(false);
            if (showChat) setShowChat(false);
            if (showEngagement) setShowEngagement(false);
          }}
          className={cn(
            'cursor-pointer rounded-2xl p-2.5 transition-all',
            showTranscript ? 'bg-blue-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="Open live multilingual transcript"
        >
          <FileText size={18} />
        </button>

        {/* Interactive Polls Button */}
        <button
          onClick={() => setShowPollsModal(true)}
          className={cn(
            'relative cursor-pointer rounded-2xl p-2.5 transition-all',
            showPollsModal ? 'bg-blue-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="Live in-meeting polls"
        >
          <BarChart3 size={18} />
          {polls && polls.filter((p) => p.isActive).length > 0 && (
            <span className="absolute -top-1 -right-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-emerald-500 px-1 text-[10px] font-bold text-white shadow-md">
              {polls.filter((p) => p.isActive).length}
            </span>
          )}
        </button>

        {/* AI Executive MoM Button */}
        <button
          onClick={() => setShowSummaryModal(true)}
          className={cn(
            'cursor-pointer rounded-2xl p-2.5 transition-all',
            showSummaryModal ? 'bg-emerald-600 text-white' : 'bg-[#19232d] text-emerald-400 hover:bg-[#4c535b]'
          )}
          title="AI Executive Minutes of Meeting (MoM)"
        >
          <Sparkles size={18} />
        </button>

        {/* Real-Time Multimodal Engagement Button */}
        <button
          onClick={() => {
            setShowEngagement((prev) => !prev);
            if (showParticipants) setShowParticipants(false);
            if (showChat) setShowChat(false);
            if (showTranscript) setShowTranscript(false);
          }}
          className={cn(
            'relative cursor-pointer rounded-2xl p-2.5 transition-all flex items-center gap-1.5',
            showEngagement
              ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/20'
              : 'bg-[#19232d] text-cyan-400 hover:bg-[#4c535b]'
          )}
          title="Multimodal Engagement Analysis (AI)"
        >
          <Activity size={18} className={cn(engagement.isEngagementEnabled && 'animate-pulse')} />
          {engagement.modelLoaded && (
            <span className="hidden sm:inline text-xs font-bold text-white">
              {(engagement.meetingScore ?? 0) > 0 ? `${engagement.meetingScore}%` : 'Analyzing...'}
            </span>
          )}
        </button>

        {/* ── Live Captions Controls ─────────────────────────────── */}
        {/* CC Toggle button */}
        <button
          onClick={toggleCaptions}
          className={cn(
            'relative cursor-pointer rounded-2xl p-2.5 transition-all flex items-center gap-1.5',
            isCaptionsEnabled
              ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/20'
              : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="Live Captions (Multilingual Speech AI)"
        >
          <Captions size={18} />
          {isCaptionsEnabled && (
            <span className="hidden sm:inline text-xs font-semibold text-white">CC</span>
          )}
        </button>

        {/* I'm Speaking — source language selector (only when captions ON) */}
        {isCaptionsEnabled && (
          <DropdownMenu>
            <DropdownMenuTrigger className="cursor-pointer rounded-2xl bg-[#19232d] hover:bg-[#4c535b] text-white flex items-center gap-1.5 px-3 py-2 text-xs font-medium transition-all border border-white/10 max-w-[140px]">
              <span className="text-blue-400 shrink-0">🎙</span>
              <span className="truncate hidden sm:inline">
                {speakingLanguage === 'auto'
                  ? 'Auto Detect'
                  : (SUPPORTED_LANGUAGES.find((l) => l.code === speakingLanguage)?.name ?? speakingLanguage.toUpperCase())}
              </span>
              <span className="text-white/40 text-[10px] shrink-0">▾</span>
            </DropdownMenuTrigger>
            <DropdownMenuContent className="border-dark-1 bg-dark-1 text-white z-50 max-h-72 overflow-y-auto w-52 mb-2">
              <div className="px-2 py-1.5 text-[11px] font-semibold text-slate-400 border-b border-dark-3 flex items-center gap-1.5">
                <span>🎙</span> I&apos;m Speaking
              </div>
              {/* Auto-detect option */}
              <DropdownMenuItem
                onClick={() => changeSpeakingLanguage('auto')}
                className={cn(
                  'cursor-pointer hover:bg-dark-3 text-xs flex items-center justify-between py-1.5',
                  speakingLanguage === 'auto' && 'bg-blue-600/30 text-blue-400 font-semibold'
                )}
              >
                <span>Auto Detect</span>
                <span className="text-white/40 text-[11px]">Whisper AI</span>
              </DropdownMenuItem>
              <DropdownMenuSeparator className="bg-dark-3" />
              {SUPPORTED_LANGUAGES.map((lang) => (
                <DropdownMenuItem
                  key={lang.code}
                  onClick={() => changeSpeakingLanguage(lang.code)}
                  className={cn(
                    'cursor-pointer hover:bg-dark-3 text-xs flex items-center justify-between py-1.5',
                    speakingLanguage === lang.code && 'bg-blue-600/30 text-blue-400 font-semibold'
                  )}
                >
                  <span>{lang.name}</span>
                  <span className="text-white/40 text-[11px]">{lang.nativeName}</span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )}

        {/* Captions In — target/preferred language selector (only when captions ON) */}
        {isCaptionsEnabled && (
          <DropdownMenu>
            <DropdownMenuTrigger className="cursor-pointer rounded-2xl bg-[#19232d] hover:bg-[#4c535b] text-white flex items-center gap-1.5 px-3 py-2 text-xs font-medium transition-all border border-white/10 max-w-[140px]">
              <span className="text-emerald-400 shrink-0">💬</span>
              <span className="truncate hidden sm:inline">
                {SUPPORTED_LANGUAGES.find((l) => l.code === targetLanguage)?.name ?? targetLanguage.toUpperCase()}
              </span>
              <span className="text-white/40 text-[10px] shrink-0">▾</span>
            </DropdownMenuTrigger>
            <DropdownMenuContent className="border-dark-1 bg-dark-1 text-white z-50 max-h-72 overflow-y-auto w-52 mb-2">
              <div className="px-2 py-1.5 text-[11px] font-semibold text-slate-400 border-b border-dark-3 flex items-center gap-1.5">
                <span>💬</span> Captions In
              </div>
              {SUPPORTED_LANGUAGES.map((lang) => (
                <DropdownMenuItem
                  key={lang.code}
                  onClick={() => changeTargetLanguage(lang.code)}
                  className={cn(
                    'cursor-pointer hover:bg-dark-3 text-xs flex items-center justify-between py-1.5',
                    targetLanguage.toLowerCase() === lang.code.toLowerCase() && 'bg-emerald-600/30 text-emerald-400 font-semibold'
                  )}
                >
                  <span>{lang.name}</span>
                  <span className="text-white/40 text-[11px]">{lang.nativeName}</span>
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )}



        {/* View Layout Selector */}
        <DropdownMenu>
          <div className="flex items-center">
            <DropdownMenuTrigger className="cursor-pointer rounded-2xl bg-[#19232d] p-2.5 hover:bg-[#4c535b]">
              <LayoutList size={18} className="text-white" />
            </DropdownMenuTrigger>
          </div>
          <DropdownMenuContent className="border-dark-1 bg-dark-1 text-white z-50">
            {['Grid', 'Speaker-Left', 'Speaker-Right'].map((item, index) => (
              <div key={index}>
                <DropdownMenuItem
                  onClick={() => setLayout(item.toLowerCase() as CallLayoutType)}
                  className="cursor-pointer hover:bg-dark-3 text-xs"
                >
                  {item}
                </DropdownMenuItem>
                <DropdownMenuSeparator className="border-dark-1" />
              </div>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>

        {/* Participants drawer toggle */}
        <button
          onClick={() => {
            setShowParticipants((prev) => !prev);
            if (showTranscript) setShowTranscript(false);
            if (showChat) setShowChat(false);
            if (showEngagement) setShowEngagement(false);
          }}
          className={cn(
            'cursor-pointer rounded-2xl p-2.5 transition-all',
            showParticipants ? 'bg-blue-600 text-white' : 'bg-[#19232d] text-white hover:bg-[#4c535b]'
          )}
          title="Participants list"
        >
          <Users size={18} />
        </button>

        {/* Meeting Info / Invite Details Button */}
        <button
          onClick={() => setShowInfoModal(true)}
          className="cursor-pointer rounded-2xl p-2.5 bg-[#19232d] text-white hover:bg-[#4c535b] transition-all shrink-0"
          title="Meeting details and invite link"
        >
          <Info size={18} />
        </button>
      </div>

      {/* ── Multilingual Live Captions Overlay ── */}
      <LiveCaptions
        captions={activeCaptions}
        isRecording={isCaptionsRecording}
        targetLanguage={targetLanguage}
      />

      {/* ── Zoom & Google Meet Modals & Overlays ── */}
      {/* Floating Animated Emojis Overlay */}
      <ReactionsOverlay />

      {/* Collaborative Whiteboard Canvas Modal */}
      <WhiteboardModal
        isOpen={showWhiteboard}
        onClose={() => setShowWhiteboard(false)}
      />

      {/* Google Meet Style Meeting Info Modal */}
      <MeetingInfoModal
        isOpen={showInfoModal}
        onClose={() => setShowInfoModal(false)}
      />

      {/* ── International Business & Enterprise Modals ── */}
      {/* Global Business HUD */}
      <GlobalBusinessHUD
        transcripts={transcripts}
        isOpen={showBusinessHUD}
        onClose={() => setShowBusinessHUD(false)}
      />

      {/* AI Executive MoM Modal */}
      <MeetingSummaryModal
        isOpen={showSummaryModal}
        onClose={() => setShowSummaryModal(false)}
        transcripts={transcripts}
      />

      {/* Executive Catch-Up Modal */}
      <CatchMeUpModal
        isOpen={showCatchMeUpModal}
        onClose={() => setShowCatchMeUpModal(false)}
        transcripts={transcripts}
      />

      {/* Live Polls Modal */}
      <MeetingPollsModal
        isOpen={showPollsModal}
        onClose={() => setShowPollsModal(false)}
      />

      {/* Host Removed Notification Modal */}
      {kickedNotice && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-4 animate-in fade-in duration-200">
          <div className="w-full max-w-sm rounded-3xl border border-red-500/40 bg-dark-1 p-6 text-center text-white shadow-2xl">
            <h3 className="text-base font-bold text-red-400 mb-2">Meeting Notice</h3>
            <p className="text-xs text-slate-300 mb-5 leading-relaxed">{kickedNotice}</p>
            <div className="flex flex-col gap-2">
              {roomId && (
                <button
                  onClick={() => router.push(`/meeting/${roomId}/summary`)}
                  className="w-full rounded-2xl bg-emerald-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-emerald-500 transition-colors shadow-md cursor-pointer"
                >
                  View Meeting Summary
                </button>
              )}
              <button
                onClick={() => router.push('/')}
                className="w-full rounded-2xl bg-blue-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-blue-500 transition-colors shadow-md cursor-pointer"
              >
                Return to Home
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Host End Meeting Confirmation Dialog */}
      {showEndConfirmModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4 animate-in fade-in duration-150">
          <div className="w-full max-w-sm rounded-3xl border border-red-500/40 bg-dark-1/95 p-6 shadow-2xl backdrop-blur-md text-white space-y-4">
            <div className="flex items-center gap-3 border-b border-dark-3 pb-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-red-600/20 text-red-400">
                <PhoneOff size={20} />
              </div>
              <div>
                <h3 className="font-bold text-base text-white">End Meeting</h3>
                <p className="text-xs text-slate-400">Choose how you want to exit</p>
              </div>
            </div>

            <p className="text-xs text-slate-300 leading-relaxed">
              Ending the meeting for all will disconnect all participants and finalize the post-meeting AI summary report.
            </p>

            <div className="flex flex-col gap-2 pt-1">
              <button
                onClick={() => {
                  setShowEndConfirmModal(false);
                  handleHostEndMeeting();
                }}
                className="flex items-center justify-center gap-2 w-full rounded-2xl bg-red-600 px-4 py-3 text-xs font-semibold text-white hover:bg-red-700 transition shadow-lg shadow-red-600/20 cursor-pointer"
              >
                <PhoneOff size={14} />
                <span>End Meeting for All</span>
              </button>

              <button
                onClick={async () => {
                  setShowEndConfirmModal(false);
                  if (isRecording) await stopRecording();
                  leaveRoom();
                  router.push('/');
                }}
                className="flex items-center justify-center gap-2 w-full rounded-2xl bg-dark-3 px-4 py-2.5 text-xs font-semibold text-slate-300 hover:bg-dark-4 hover:text-white transition cursor-pointer"
              >
                <span>Leave Meeting Only</span>
              </button>

              <button
                onClick={() => setShowEndConfirmModal(false)}
                className="w-full rounded-2xl border border-dark-3 bg-transparent py-2 text-xs font-medium text-slate-400 hover:text-white hover:bg-dark-3/50 transition cursor-pointer"
              >
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Host End Meeting Progression Overlay Modal */}
      {endingStage && (
        <div className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-black/90 backdrop-blur-md text-white p-6 animate-in fade-in duration-200">
          <div className="flex flex-col items-center gap-4 max-w-sm text-center rounded-3xl border border-dark-3 bg-dark-1/95 p-8 shadow-2xl">
            <div className="h-10 w-10 animate-spin rounded-full border-4 border-blue-500 border-t-transparent shadow-lg shadow-blue-500/20" />
            <div className="space-y-1">
              <h3 className="text-lg font-bold tracking-tight text-white">{endingStage}</h3>
              <p className="text-xs text-slate-400">Processing real conversation and engagement metrics...</p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

export default MeetingRoom;

