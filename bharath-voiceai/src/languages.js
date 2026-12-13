// Supported Indian languages with all metadata
export const LANGUAGES = [
  {
    code: 'hi-IN',
    translationCode: 'hi',
    name: 'Hindi',
    nativeName: 'हिन्दी',
    fontClass: 'font-hindi',
    flag: '🇮🇳',
  },
  {
    code: 'kn-IN',
    translationCode: 'kn',
    name: 'Kannada',
    nativeName: 'ಕನ್ನಡ',
    fontClass: 'font-kannada',
    flag: '🇮🇳',
  },
  {
    code: 'te-IN',
    translationCode: 'te',
    name: 'Telugu',
    nativeName: 'తెలుగు',
    fontClass: 'font-telugu',
    flag: '🇮🇳',
  },
  {
    code: 'ta-IN',
    translationCode: 'ta',
    name: 'Tamil',
    nativeName: 'தமிழ்',
    fontClass: 'font-tamil',
    flag: '🇮🇳',
  },
  {
    code: 'ml-IN',
    translationCode: 'ml',
    name: 'Malayalam',
    nativeName: 'മലയാളം',
    fontClass: 'font-malayalam',
    flag: '🇮🇳',
  },
  {
    code: 'mr-IN',
    translationCode: 'mr',
    name: 'Marathi',
    nativeName: 'मराठी',
    fontClass: 'font-marathi',
    flag: '🇮🇳',
  },
  {
    code: 'gu-IN',
    translationCode: 'gu',
    name: 'Gujarati',
    nativeName: 'ગુજરાતી',
    fontClass: 'font-gujarati',
    flag: '🇮🇳',
  },
  {
    code: 'bn-IN',
    translationCode: 'bn',
    name: 'Bengali',
    nativeName: 'বাংলা',
    fontClass: 'font-bengali',
    flag: '🇮🇳',
  },
  {
    code: 'en-IN',
    translationCode: 'en',
    name: 'English',
    nativeName: 'English',
    fontClass: '',
    flag: '🇮🇳',
  },
]

export function getLangByCode(code) {
  return LANGUAGES.find((l) => l.code === code) || LANGUAGES[0]
}

export function getLangByTranslationCode(code) {
  return LANGUAGES.find((l) => l.translationCode === code) || LANGUAGES[0]
}
