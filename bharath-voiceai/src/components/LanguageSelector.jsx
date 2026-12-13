import { LANGUAGES } from '../languages'

export default function LanguageSelector({ sourceLang, targetLang, onSourceChange, onTargetChange, onSwap }) {
  return (
    <div className="card">
      <div className="flex items-center gap-3">
        {/* Source Language */}
        <div className="flex-1">
          <label className="block text-xs font-semibold text-gray-500 dark:text-gray-400 mb-1.5 uppercase tracking-wide">
            🎤 Speak In
          </label>
          <select
            value={sourceLang}
            onChange={(e) => onSourceChange(e.target.value)}
            className="select-lang"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.nativeName} — {lang.name}
              </option>
            ))}
          </select>
        </div>

        {/* Swap Button */}
        <button
          onClick={onSwap}
          className="mt-5 p-2.5 rounded-xl bg-orange-50 hover:bg-orange-100 dark:bg-orange-900/20 dark:hover:bg-orange-900/40
                     text-orange-500 transition-all duration-200 active:scale-90 flex-shrink-0"
          title="Swap languages"
        >
          <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2.5}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M7 16V4m0 0L3 8m4-4l4 4M17 8v12m0 0l4-4m-4 4l-4-4" />
          </svg>
        </button>

        {/* Target Language */}
        <div className="flex-1">
          <label className="block text-xs font-semibold text-gray-500 dark:text-gray-400 mb-1.5 uppercase tracking-wide">
            🌐 Translate To
          </label>
          <select
            value={targetLang}
            onChange={(e) => onTargetChange(e.target.value)}
            className="select-lang"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.nativeName} — {lang.name}
              </option>
            ))}
          </select>
        </div>
      </div>
    </div>
  )
}
