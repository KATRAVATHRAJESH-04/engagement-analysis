import { useState } from 'react'

export default function TranscriptBox({ transcript, interimTranscript, fontClass, langName, onClear }) {
  const [copied, setCopied] = useState(false)

  const fullText = transcript + (interimTranscript ? ' ' + interimTranscript : '')

  const handleCopy = async () => {
    if (!transcript) return
    await navigator.clipboard.writeText(transcript)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="card flex flex-col gap-3 min-h-[160px]">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-lg">📝</span>
          <h3 className="font-semibold text-gray-700 dark:text-gray-300 text-sm">
            Transcript
            {langName && (
              <span className="ml-2 text-xs font-normal text-gray-400 dark:text-gray-500">
                ({langName})
              </span>
            )}
          </h3>
        </div>
        <div className="flex items-center gap-2">
          {transcript && (
            <button
              onClick={onClear}
              className="btn-secondary text-xs px-3 py-1.5"
              title="Clear transcript"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
              </svg>
              Clear
            </button>
          )}
          <button
            onClick={handleCopy}
            disabled={!transcript}
            className="btn-secondary text-xs px-3 py-1.5"
            title="Copy to clipboard"
          >
            {copied ? (
              <>
                <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5 text-green-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M5 13l4 4L19 7" />
                </svg>
                Copied!
              </>
            ) : (
              <>
                <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M8 16H6a2 2 0 01-2-2V6a2 2 0 012-2h8a2 2 0 012 2v2m-6 12h8a2 2 0 002-2v-8a2 2 0 00-2-2h-8a2 2 0 00-2 2v8a2 2 0 002 2z" />
                </svg>
                Copy
              </>
            )}
          </button>
        </div>
      </div>

      {/* Content */}
      <div className={`flex-1 text-base leading-relaxed ${fontClass}`}>
        {fullText ? (
          <p className="text-gray-800 dark:text-gray-200">
            <span>{transcript}</span>
            {interimTranscript && (
              <span className="text-gray-400 dark:text-gray-500 italic"> {interimTranscript}</span>
            )}
          </p>
        ) : (
          <p className="text-gray-300 dark:text-gray-600 italic text-sm">
            Your speech will appear here as you speak...
          </p>
        )}
      </div>

      {/* Word count */}
      {transcript && (
        <div className="text-xs text-gray-400 dark:text-gray-600 text-right">
          {transcript.trim().split(/\s+/).filter(Boolean).length} words
        </div>
      )}
    </div>
  )
}
