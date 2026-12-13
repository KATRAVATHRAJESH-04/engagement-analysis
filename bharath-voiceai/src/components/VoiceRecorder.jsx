import { useState, useEffect, useRef, useCallback } from 'react'

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition

export default function VoiceRecorder({ sourceLang, onTranscript, onInterimTranscript, onRecordingChange }) {
  const [isRecording, setIsRecording] = useState(false)
  const [isSupported, setIsSupported] = useState(true)
  const recognitionRef = useRef(null)

  useEffect(() => {
    if (!SpeechRecognition) {
      setIsSupported(false)
      return
    }
  }, [])

  // Stop and restart recognition when language changes mid-session
  useEffect(() => {
    if (isRecording) {
      stopRecognition()
      setTimeout(() => startRecognition(), 200)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sourceLang])

  const startRecognition = useCallback(() => {
    if (!SpeechRecognition) return

    const recognition = new SpeechRecognition()
    recognition.lang = sourceLang
    recognition.continuous = true
    recognition.interimResults = true
    recognition.maxAlternatives = 1

    recognition.onstart = () => {
      setIsRecording(true)
      onRecordingChange(true)
    }

    recognition.onresult = (event) => {
      let interim = ''
      let final = ''

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript
        if (event.results[i].isFinal) {
          final += transcript + ' '
        } else {
          interim += transcript
        }
      }

      if (final) onTranscript(final.trim())
      onInterimTranscript(interim)
    }

    recognition.onerror = (event) => {
      console.error('Speech recognition error:', event.error)
      if (event.error === 'not-allowed') {
        alert('Microphone access denied. Please allow microphone permissions in your browser.')
      }
      setIsRecording(false)
      onRecordingChange(false)
    }

    recognition.onend = () => {
      // Auto-restart if still supposed to be recording
      if (recognitionRef.current === recognition && isRecording) {
        try { recognition.start() } catch (_) {}
      }
    }

    recognitionRef.current = recognition
    recognition.start()
  }, [sourceLang, onTranscript, onInterimTranscript, onRecordingChange, isRecording])

  const stopRecognition = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null // Prevent auto-restart
      recognitionRef.current.stop()
      recognitionRef.current = null
    }
    setIsRecording(false)
    onRecordingChange(false)
    onInterimTranscript('')
  }, [onRecordingChange, onInterimTranscript])

  const toggleRecording = () => {
    if (isRecording) {
      stopRecognition()
    } else {
      startRecognition()
    }
  }

  if (!isSupported) {
    return (
      <div className="card text-center py-8">
        <div className="text-4xl mb-3">⚠️</div>
        <p className="text-gray-600 dark:text-gray-400 font-medium">Speech recognition not supported</p>
        <p className="text-sm text-gray-500 dark:text-gray-500 mt-1">
          Please use <strong>Google Chrome</strong> or <strong>Microsoft Edge</strong>
        </p>
      </div>
    )
  }

  return (
    <div className="card flex flex-col items-center gap-5 py-8">
      {/* Waveform Animation */}
      <div className="h-10 flex items-center gap-1">
        {isRecording ? (
          Array.from({ length: 7 }).map((_, i) => (
            <span
              key={i}
              className="wave-bar"
              style={{ animationDelay: `${i * 0.12}s` }}
            />
          ))
        ) : (
          <div className="flex items-center gap-1">
            {Array.from({ length: 7 }).map((_, i) => (
              <span
                key={i}
                className="inline-block w-1 h-5 rounded-full bg-gray-200 dark:bg-gray-700"
              />
            ))}
          </div>
        )}
      </div>

      {/* Mic Button */}
      <button
        onClick={toggleRecording}
        className={`
          w-20 h-20 rounded-full flex items-center justify-center
          transition-all duration-300 font-bold text-3xl
          ${isRecording
            ? 'bg-red-500 hover:bg-red-600 shadow-[0_0_0_0_rgba(239,68,68,0.7)] animate-[pulse-ring_1.5s_cubic-bezier(0.215,0.61,0.355,1)_infinite]'
            : 'bg-orange-500 hover:bg-orange-600 shadow-lg hover:shadow-orange-200 dark:hover:shadow-orange-900'
          }
          text-white active:scale-90
        `}
        title={isRecording ? 'Stop recording' : 'Start recording'}
      >
        {isRecording ? (
          <svg xmlns="http://www.w3.org/2000/svg" className="w-8 h-8" fill="currentColor" viewBox="0 0 24 24">
            <rect x="6" y="6" width="12" height="12" rx="1" />
          </svg>
        ) : (
          <svg xmlns="http://www.w3.org/2000/svg" className="w-8 h-8" fill="currentColor" viewBox="0 0 24 24">
            <path d="M12 1a4 4 0 0 1 4 4v6a4 4 0 0 1-8 0V5a4 4 0 0 1 4-4zm7 9a1 1 0 0 1 1 1 8 8 0 0 1-7 7.94V21h2a1 1 0 0 1 0 2H9a1 1 0 0 1 0-2h2v-2.06A8 8 0 0 1 4 11a1 1 0 0 1 2 0 6 6 0 0 0 12 0 1 1 0 0 1 1-1z" />
          </svg>
        )}
      </button>

      {/* Status Text */}
      <div className="text-center">
        <p className={`font-semibold text-sm ${isRecording ? 'text-red-500' : 'text-gray-500 dark:text-gray-400'}`}>
          {isRecording ? '● Recording... speak now' : 'Tap to start recording'}
        </p>
        {isRecording && (
          <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">Tap again to stop</p>
        )}
      </div>
    </div>
  )
}
