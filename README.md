# 🌐 Multilingual AI Video Conferencing Platform (Self-Hosted Architecture)

A production-oriented, real-time multilingual video conferencing web application designed to break language barriers between meeting participants using **zero external API keys**.

---

## 🚀 Key Features

* **Zero API Key Dependence**: Runs entirely self-hosted using `faster-whisper` and `LibreTranslate`.
* **Automatic Speech-to-Text & Language Detection**: Captures microphone audio and transcribes speech into text while detecting spoken language automatically.
* **Per-Participant Personalized Translations**: Participants independently select their preferred language. The system translates speech into each participant's selected language in real time.
* **WebRTC Video Conferencing**: Real-time peer-to-peer audio and video streaming with camera/mic controls, active speaker highlights, and screen sharing.
* **Socket.IO Real-Time Caption & Audio Pipeline**: Audio streams from browser -> faster-whisper -> LibreTranslate -> Socket.IO broadcast -> individual participant captions.
* **Resilient Fallback Mode**: If self-hosted AI services are offline, the frontend gracefully falls back to browser-native Web Speech STT and mock translations so video calls are never interrupted.

---

## 🏗️ Self-Hosted Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                       Browser Frontend                      │
│            React + TypeScript + WebRTC + Socket.IO          │
└──────────────┬──────────────────────────────┬───────────────┘
               │ (Audio Chunks & Captions)    │ (WebRTC Signals)
               ▼                              ▼
┌──────────────────────────────┐  ┌───────────────────────────┐
│     Node.js Backend Server   │  │   Next.js Signaling Route │
│     Express + Socket.IO      │  │     (SSE Signaling Bus)   │
└───────┬──────────────┬───────┘  └───────────────────────────┘
        │              │
        ▼              ▼
┌──────────────┐  ┌──────────────────┐
│ faster-      │  │ LibreTranslate   │
│ whisper      │  │ Translation      │
│ Service      │  │ Service          │
│ (FastAPI)    │  │ (Docker)         │
└──────────────┘  └──────────────────┘
```

---

## 📦 Service Breakdown

1. **Frontend (Next.js 14 / TypeScript)**:
   - Port `3000`
   - Real-time WebRTC media rendering & layout views (Grid, Speaker-Left, Speaker-Right).
   - Live Caption panel with toggleable provider badges (`⚡ Whisper AI`, `🔤 Local STT`).

2. **Backend Server (Node.js + Socket.IO)**:
   - Port `4000`
   - Handles room membership, language preferences, audio chunk processing, and multi-tenant translation routing.

3. **Speech Service (`faster-whisper` + FastAPI)**:
   - Port `8001`
   - Self-hosted Speech-to-Text and automatic language detection engine.

4. **Translation Service (`LibreTranslate`)**:
   - Port `5000`
   - Self-hosted neural machine translation service covering 20+ Indian and global languages.

---

## 🛠️ Quick Start with Docker Compose

### Prerequisites
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.

### Launch All Services
```bash
docker compose up --build
```

Access the application at: `http://localhost:3000`

---

## 💻 Manual Local Development (Without Docker)

You can run services individually during development:

### 1. Start the Node.js Backend Server
```bash
cd server
npm install
npm run dev
```
*(Backend runs on `http://localhost:4000`)*

### 2. Start the Frontend Next.js App
```bash
npm install
npm run dev
```
*(Frontend runs on `http://localhost:3000`)*

### 3. (Optional) Start Python Speech Service
```bash
cd speech-service
pip install -r requirements.txt
uvicorn main:app --port 8001 --reload
```

---

## 📡 API Contracts & Socket.IO Events

### Socket.IO Events (`ws://localhost:4000`)
* **`join-room`**: `{ roomId, userId, username, preferredLanguage }`
* **`language-preference`**: `{ roomId, preferredLanguage }`
* **`audio-chunk`**: Meta `{ roomId, speakerId, speakerName }` + raw audio ArrayBuffer
* **`caption-update`**:
  ```json
  {
    "speakerId": "user123",
    "speakerName": "Rahul",
    "sourceLanguage": "hi",
    "targetLanguage": "en",
    "originalText": "आप कैसे हैं?",
    "translatedText": "How are you?",
    "timestamp": "2026-08-25T10:00:00Z"
  }
  ```

### REST Endpoints
* **`POST /api/speech/transcribe`**: Accepts multipart WAV/WebM audio; returns transcript & detected language code.
* **`POST /api/translate`**: Accepts `{ text, sourceLanguage, targetLanguage }`; returns translated text.
* **`GET /api/languages`**: Returns list of supported language codes and names.

---

## 🧪 Verification & Testing Scenarios

1. **Scenario 1 (Hindi -> English)**: Speaker in Tab 1 speaks Hindi (`आप कैसे हैं?`), listener in Tab 2 with English preference receives `How are you?`.
2. **Scenario 2 (Hindi -> Telugu)**: Speaker in Tab 1 speaks Hindi, listener with Telugu preference receives `మీరు ఎలా ఉన్నారు?`.
3. **Scenario 3 (Same Language)**: Speaker & listener both have English selected -> original transcript delivered directly without translation.
4. **Scenario 4 (Service Interruption)**: If Docker services are stopped, frontend fallback activates automatically without breaking WebRTC audio/video call.
