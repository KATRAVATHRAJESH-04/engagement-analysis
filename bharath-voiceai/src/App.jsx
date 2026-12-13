import { useState, useEffect, useCallback, useRef } from 'react'
import LanguageSelector from './components/LanguageSelector'
import VoiceRecorder from './components/VoiceRecorder'
import TranscriptBox from './components/TranscriptBox'
import TranslationBox from './components/TranslationBox'
import { LANGUAGES, getLangByCode } from './languages'
import { translateText } from './translate'

const TRANSLATE_DEBOUNCE_MS = 800

export default function App() {
  // Language state
  const [sourceLang, setSourceLang] = useState('hi-IN')
  const [targetLang, setTargetLang] = useState('en-IN')

  // Recording state
  const [isRecording, setIsRecording] = useState(false)

  // Transcript state
  const [transcript, setTranscript] = useState('')
  const [interimTranscript, setInterimTranscript] = useState('')

  // Translation state
  const [translation, setTranslation] = useState('')
  const [isTranslating, setIsTranslating] = useState(false)
  const [translationError, setTranslationError] = useState('')

  // Dark mode
  const [darkMode, setDarkMode] = useState(() => {
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches
  })

  // Debounce timer ref
  const translateTimer = useRef(null)

  // Apply dark mode
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
  }, [darkMode])

  // Translate whenever transcript or languages change (debounced)
  useEffect(() => {
    if (!transcript.trim()) {
      setTranslation('')
      setTranslationError('')
      return
    }

    const srcCode = getLangByCode(sourceLang).translationCode
    const tgtCode = getLangByCode(targetLang).translationCode

    if (srcCode === tgtCode) {
      setTranslation(transcript)
      setTranslationError('')
      return
    }

    clearTimeout(translateTimer.current)
    translateTimer.current = setTimeout(async () => {
      setIsTranslating(true)
      setTranslationError('')
      try {
        const result = await translateText(transcript, srcCode, tgtCode)
        setTranslation(result)
      } catch (err) {
        setTranslationError('Translation failed. Check your internet connection and try again.')
        console.error(err)
      } finally {
        setIsTranslating(false)
      }
    }, TRANSLATE_DEBOUNCE_MS)

    return () => clearTimeout(translateTimer.current)
  }, [transcript, sourceLang, targetLang])

  // Append new final transcript chunks
  const handleTranscript = useCallback((newChunk) => {
    setTranscript((prev) => {
      const separator = prev && !prev.endsWith(' ') ? ' ' : ''
      return prev + separator + newChunk
    })
  }, [])

  const handleClearTranscript = () => {
    setTranscript('')
    setInterimTranscript('')
    setTranslation('')
    setTranslationError('')
  }

  const handleSwapLanguages = () => {
    setSourceLang(targetLang)
    setTargetLang(sourceLang)
    setTranscript('')
    setInterimTranscript('')
    setTranslation('')
  }

  const sourceLangInfo = getLangByCode(sourceLang)
  const targetLangInfo = getLangByCode(targetLang)

  return (
    <div className="min-h-screen bg-gradient-to-br from-orange-50 via-white to-green-50 dark:from-gray-950 dark:via-gray-900 dark:to-gray-950 transition-colors duration-300">
      {/* Header */}
      <header className="sticky top-0 z-10 bg-white/80 dark:bg-gray-900/80 backdrop-blur-md border-b border-gray-200 dark:border-gray-800">
        <div className="max-w-3xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            {/* Tricolor bar */}
            <div className="flex flex-col gap-0.5">
              <div className="w-5 h-1 rounded-full bg-orange-500" />
              <div className="w-5 h-1 rounded-full bg-white border border-gray-200 dark:border-gray-700" />
              <div className="w-5 h-1 rounded-full bg-green-600" />
            </div>
            <div>
              <h1 className="font-bold text-lg text-gray-900 dark:text-white leading-tight">
                Bharat <span className="text-orange-500">VoiceAI</span>
              </h1>
              <p className="text-xs text-gray-500 dark:text-gray-400 leading-tight">
                Real-time speech · 9 Indian languages
              </p>
            </div>
          </div>

          {/* Dark mode toggle */}
          <button
            onClick={() => setDarkMode(!darkMode)}
            className="p-2 rounded-xl bg-gray-100 hover:bg-gray-200 dark:bg-gray-800 dark:hover:bg-gray-700 transition-colors"
            title="Toggle dark mode"
          >
            {darkMode ? (
              <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5 text-yellow-400" fill="currentColor" viewBox="0 0 24 24">
                <path d="M12 2a10 10 0 100 20A10 10 0 0012 2zm0 2a8 8 0 110 16A8 8 0 0112 4zm0 1a7 7 0 100 14A7 7 0 0012 5z" />
                <circle cx="12" cy="12" r="4" />
              </svg>
            ) : (
              <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5 text-gray-600" fill="currentColor" viewBox="0 0 24 24">
                <path d="M21 12.79A9 9 0 1111.21 3 7 7 0 0021 12.79z" />
              </svg>
            )}
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-3xl mx-auto px-4 py-6 flex flex-col gap-5">
        {/* Language Selector */}
        <LanguageSelector
          sourceLang={sourceLang}
          targetLang={targetLang}
          onSourceChange={setSourceLang}
          onTargetChange={setTargetLang}
          onSwap={handleSwapLanguages}
        />

        {/* Voice Recorder */}
        <VoiceRecorder
          sourceLang={sourceLang}
          onTranscript={handleTranscript}
          onInterimTranscript={setInterimTranscript}
          onRecordingChange={setIsRecording}
        />

        {/* Transcript & Translation side by side on wide screens */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <TranscriptBox
            transcript={transcript}
            interimTranscript={interimTranscript}
            fontClass={sourceLangInfo.fontClass}
            langName={sourceLangInfo.name}
            onClear={handleClearTranscript}
          />
          <TranslationBox
            translation={translation}
            isLoading={isTranslating}
            error={translationError}
            fontClass={targetLangInfo.fontClass}
            langName={targetLangInfo.name}
            targetLang={targetLang}
          />
        </div>

        {/* Feature chips */}
        <div className="flex flex-wrap gap-2 justify-center text-xs text-gray-400 dark:text-gray-600">
          {['🎤 Real-time STT', '🌐 9 Indian Languages', '🔊 TTS Playback', '📋 Copy Text', '🌗 Dark Mode', '⚡ No Sign-up Needed'].map((f) => (
            <span key={f} className="px-3 py-1 rounded-full bg-gray-100 dark:bg-gray-800 text-gray-500 dark:text-gray-400">
              {f}
            </span>
          ))}
        </div>
      </main>

      {/* Footer */}
      <footer className="text-center py-6 text-xs text-gray-400 dark:text-gray-600">
        <p>Bharat VoiceAI · Built with ❤️ for India · Uses Web Speech API + MyMemory Translation</p>
        <p className="mt-1">Works best on Google Chrome · Requires microphone permission</p>
      </footer>
    </div>
  )
}
