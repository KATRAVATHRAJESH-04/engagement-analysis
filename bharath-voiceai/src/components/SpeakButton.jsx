import { useState } from 'react'

export default function SpeakButton({ text, lang, disabled }) {
  const [isSpeaking, setIsSpeaking] = useState(false)

  const speak = () => {
    if (!text || !window.speechSynthesis) return

    // Cancel any ongoing speech
    window.speechSynthesis.cancel()

    if (isSpeaking) {
      setIsSpeaking(false)
      return
    }

    const utterance = new SpeechSynthesisUtterance(text)
    utterance.lang = lang

    // Try to pick a voice matching the language
    const voices = window.speechSynthesis.getVoices()
    const matchingVoice = voices.find((v) => v.lang.startsWith(lang.slice(0, 2)))
    if (matchingVoice) utterance.voice = matchingVoice

    utterance.rate = 0.9
    utterance.pitch = 1
    utterance.volume = 1

    utterance.onstart = () => setIsSpeaking(true)
    utterance.onend = () => setIsSpeaking(false)
    utterance.onerror = () => setIsSpeaking(false)

    window.speechSynthesis.speak(utterance)
  }

  return (
    <button
      onClick={speak}
      disabled={disabled || !text}
      className={`btn-secondary ${isSpeaking ? 'text-orange-500 bg-orange-50 dark:bg-orange-900/20' : ''}`}
      title={isSpeaking ? 'Stop speaking' : 'Read translation aloud'}
    >
      {isSpeaking ? (
        <>
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
          </svg>
          Stop
        </>
      ) : (
        <>
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M15.536 8.464a5 5 0 010 7.072M12 6v12m0 0l-3-3m3 3l3-3M9 8.46a5 5 0 000 7.08" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M5.5 15.5c-1.5-1.5-1.5-4 0-5.5" />
          </svg>
          Listen
        </>
      )}
    </button>
  )
}
