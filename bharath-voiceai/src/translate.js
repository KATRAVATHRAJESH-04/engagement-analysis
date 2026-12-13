/**
 * Translate text using MyMemory API (free, no API key required for basic use)
 * @param {string} text - Text to translate
 * @param {string} fromCode - Source language code (e.g., 'hi')
 * @param {string} toCode - Target language code (e.g., 'ta')
 * @returns {Promise<string>} - Translated text
 */
export async function translateText(text, fromCode, toCode) {
  if (!text || !text.trim()) return ''
  if (fromCode === toCode) return text

  const langPair = `${fromCode}|${toCode}`
  const url = `https://api.mymemory.translated.net/get?q=${encodeURIComponent(text)}&langpair=${langPair}`

  const response = await fetch(url)
  if (!response.ok) {
    throw new Error(`Translation API error: ${response.status}`)
  }

  const data = await response.json()

  if (data.responseStatus === 200) {
    return data.responseData.translatedText
  } else {
    throw new Error(data.responseDetails || 'Translation failed')
  }
}
