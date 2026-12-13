/**
 * RecordingStore — IndexedDB Repository for Meeting Recordings
 *
 * Stores recorded video blobs in IndexedDB (supports GB-level data, unlike localStorage).
 * Each recording is a WebM/video blob captured via MediaRecorder during a meeting.
 */

export interface RecordingRecord {
  id: string;
  meetingId: string;
  title: string;
  startedAt: string;        // ISO timestamp when recording started
  endedAt: string;          // ISO timestamp when recording stopped
  durationSeconds: number;
  sizeBytes: number;
  mimeType: string;         // e.g. "video/webm"
  blob: Blob;
}

export interface RecordingMeta extends Omit<RecordingRecord, 'blob'> {
  // Metadata without the blob — used for listing
}

const DB_NAME = 'yoom_recordings_db';
const DB_VERSION = 1;
const STORE_NAME = 'recordings';

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = (event) => {
      const db = (event.target as IDBOpenDBRequest).result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('meetingId', 'meetingId', { unique: false });
        store.createIndex('startedAt', 'startedAt', { unique: false });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

/** Save a new recording to IndexedDB */
export async function saveRecording(recording: RecordingRecord): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    store.put(recording);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error); };
  });
}

/** Get all recording metadata (without blob) for listing */
export async function getAllRecordingsMeta(): Promise<RecordingMeta[]> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const request = store.getAll();

    request.onsuccess = () => {
      const all: RecordingRecord[] = request.result || [];
      // Sort newest first, strip blob for lightweight listing
      const metas: RecordingMeta[] = all
        .sort((a, b) => new Date(b.startedAt).getTime() - new Date(a.startedAt).getTime())
        .map(({ blob: _blob, ...meta }) => meta);
      db.close();
      resolve(metas);
    };
    request.onerror = () => { db.close(); reject(request.error); };
  });
}

/** Get a single full recording (with blob) by ID — for playback */
export async function getRecordingById(id: string): Promise<RecordingRecord | null> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const request = store.get(id);

    request.onsuccess = () => { db.close(); resolve(request.result || null); };
    request.onerror = () => { db.close(); reject(request.error); };
  });
}

/** Delete a recording by ID */
export async function deleteRecording(id: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    store.delete(id);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error); };
  });
}

/** Format bytes to human-readable size */
export function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${sizes[i]}`;
}

/** Format seconds to mm:ss */
export function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
}
