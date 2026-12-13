export interface PeerInfo {
  peerId: string;
  username: string;
  isHost?: boolean;
}

export interface CaptionSignalEvent {
  transcriptId: string;
  speakerId: string;
  speakerName: string;
  text: string;
  sourceLanguage: string;
  timestamp: number;
  isFinal: boolean;
}

export interface ChatMessageEvent {
  id: string;
  senderId: string;
  senderName: string;
  text: string;
  timestamp: number;
}

export interface ReactionEvent {
  id: string;
  senderId: string;
  senderName: string;
  emoji: string;
  timestamp: number;
}

export interface HandRaiseEvent {
  senderId: string;
  senderName: string;
  isRaised: boolean;
}

export interface WhiteboardDrawEvent {
  prevX: number;
  prevY: number;
  currX: number;
  currY: number;
  color: string;
  size: number;
  isEraser: boolean;
  clear?: boolean;
}

export interface HostActionEvent {
  action: 'mute-all' | 'mute-user' | 'kick-user' | 'end-meeting';
  targetUserId?: string;
  byHostId: string;
  byHostName: string;
  byPeerId?: string;
}

export interface PinTileEvent {
  pinnedUserId: string | null;
  byUserId: string;
}

export interface PollOption {
  id: string;
  text: string;
  votes: number;
}

export interface PollData {
  id: string;
  question: string;
  options: PollOption[];
  creatorId: string;
  creatorName: string;
  isActive: boolean;
  totalVotes: number;
  votedUserIds: string[];
}

export interface PollCreateEvent {
  poll: PollData;
}

export interface PollVoteEvent {
  pollId: string;
  optionId: string;
  userId: string;
}

export interface PollEndEvent {
  pollId: string;
}

export interface SignalMessage {
  type:
    | 'join'
    | 'existing-peers'
    | 'peer-joined'
    | 'peer-left'
    | 'offer'
    | 'answer'
    | 'ice-candidate'
    | 'mute-status'
    | 'caption'
    | 'chat'
    | 'reaction'
    | 'hand-raise'
    | 'whiteboard'
    | 'host-action'
    | 'pin-tile'
    | 'poll-create'
    | 'poll-vote'
    | 'poll-end'
    | 'meeting-ended';
  roomId?: string;
  senderId: string;
  senderName?: string;
  targetId?: string;
  offer?: any;
  answer?: any;
  candidate?: any;
  candidates?: any[];
  peers?: PeerInfo[];
  isMicMuted?: boolean;
  isCamOff?: boolean;
  captionEvent?: CaptionSignalEvent;
  chatEvent?: ChatMessageEvent;
  reactionEvent?: ReactionEvent;
  handRaiseEvent?: HandRaiseEvent;
  whiteboardEvent?: WhiteboardDrawEvent;
  hostActionEvent?: HostActionEvent;
  pinTileEvent?: PinTileEvent;
  pollCreateEvent?: PollCreateEvent;
  pollVoteEvent?: PollVoteEvent;
  pollEndEvent?: PollEndEvent;
  isHost?: boolean;
}

// Global in-memory signaling bus for Next.js dev server & runtime
class SignalingBus {
  private rooms: Map<string, Map<string, { username: string; isHost?: boolean; controller: ReadableStreamDefaultController }>> = new Map();

  public addClient(roomId: string, peerId: string, username: string, controller: ReadableStreamDefaultController, isHost?: boolean) {
    if (!this.rooms.has(roomId)) {
      this.rooms.set(roomId, new Map());
    }
    const room = this.rooms.get(roomId)!;

    // Send existing peers list to joining peer
    const existingPeers: PeerInfo[] = [];
    room.forEach((info, id) => {
      existingPeers.push({
        peerId: id,
        username: info.username,
        isHost: info.isHost,
      });
    });

    room.set(peerId, { username, isHost, controller });

    // Notify joining peer of existing peers
    this.sendToController(controller, {
      type: 'existing-peers',
      senderId: 'system',
      peers: existingPeers,
    });

    // Notify other peers in room about new peer
    this.broadcastToRoom(roomId, peerId, {
      type: 'peer-joined',
      senderId: peerId,
      senderName: username,
      isHost,
    });
  }

  public removeClient(roomId: string, peerId: string) {
    const room = this.rooms.get(roomId);
    if (room) {
      room.delete(peerId);
      if (room.size === 0) {
        this.rooms.delete(roomId);
      } else {
        this.broadcastToRoom(roomId, peerId, {
          type: 'peer-left',
          senderId: peerId,
        });
      }
    }
  }

  public sendSignal(message: SignalMessage) {
    const { roomId, targetId, senderId } = message;
    if (!roomId) return;

    const room = this.rooms.get(roomId);
    if (!room) return;

    if (targetId) {
      const target = room.get(targetId);
      if (target) {
        this.sendToController(target.controller, message);
      }
    } else {
      // Broadcast to everyone else in the room
      this.broadcastToRoom(roomId, senderId, message);
    }
  }

  private broadcastToRoom(roomId: string, senderId: string, message: SignalMessage) {
    const room = this.rooms.get(roomId);
    if (!room) return;

    room.forEach((client, peerId) => {
      if (peerId !== senderId) {
        this.sendToController(client.controller, message);
      }
    });
  }

  private sendToController(controller: ReadableStreamDefaultController, message: SignalMessage) {
    try {
      const data = `data: ${JSON.stringify(message)}\n\n`;
      controller.enqueue(sharedTextEncoder.encode(data));
    } catch (err) {
      console.error('Error sending SSE message:', err);
    }
  }
}

const sharedTextEncoder = new TextEncoder();

// Global instance attached to globalThis to survive Next.js module reloads
const globalForSignaling = globalThis as unknown as { signalingBus?: SignalingBus };
export const signalingBus = globalForSignaling.signalingBus || new SignalingBus();
if (process.env.NODE_ENV !== 'production') globalForSignaling.signalingBus = signalingBus;
