import { useState } from 'react'
import SpeakButton from './SpeakButton'

export default function TranslationBox({ translation, isLoading, error, fontClass, langName, targetLang }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    if (!translation) return
    await navigator.clipboard.writeText(translation)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  return (
    <div className="card flex flex-col gap-3 min-h-[160px] border-orange-100 dark:border-orange-900/30">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-lg">🌐</span>
          <h3 className="font-semibold text-gray-700 dark:text-gray-300 text-sm">
            Translation
            {langName && (
              <span className="ml-2 text-xs font-normal text-gray-400 dark:text-gray-500">
                ({langName})
              </span>
            )}
          </h3>
        </div>
        <div className="flex items-center gap-2">
          <SpeakButton text={translation} lang={targetLang} disabled={isLoading || !translation} />
          <button
            onClick={handleCopy}
            disabled={!translation}
            className="btn-secondary text-xs px-3 py-1.5"
            title="Copy translation"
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
        {isLoading ? (
          <div className="flex items-center gap-3 text-gray-400 dark:text-gray-500">
            <svg className="w-4 h-4 animate-spin" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            <span className="text-sm italic">Translating...</span>
          </div>
        ) : error ? (
          <div className="flex items-start gap-2 text-red-500 dark:text-red-400">
            <svg className="w-4 h-4 mt-0.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
            <p className="text-sm">{error}</p>
          </div>
        ) : translation ? (
          <p className="text-gray-800 dark:text-gray-200">{translation}</p>
        ) : (
          <p className="text-gray-300 dark:text-gray-600 italic text-sm">
            Translation will appear here automatically...
          </p>
        )}
      </div>

      {/* Powered by */}
      {translation && !isLoading && (
        <div className="text-xs text-gray-400 dark:text-gray-600 text-right">
          Powered by MyMemory API
        </div>
      )}
    </div>
  )
}
