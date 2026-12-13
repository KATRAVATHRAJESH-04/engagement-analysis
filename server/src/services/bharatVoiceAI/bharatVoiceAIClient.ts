/**
 * server/src/services/bharatVoiceAI/bharatVoiceAIClient.ts
 * Dedicated client for communicating with BharatVoiceAI microservice (:8000).
 * Handles ASR, Language Identification, and Machine Translation.
 */

export interface ASRResult {
  transcript: string;
  confidence: number;
  lang_detected: string;
  processing_ms?: number;
}

export interface TranslationResult {
  translation: string;
  confidence: number;
  src_lang: string;
  tgt_lang: string;
  processing_ms?: number;
}

export class BharatVoiceAIClient {
  private baseUrl: string;
  private apiKey: string;

  constructor(baseUrl?: string, apiKey?: string) {
    this.baseUrl = (baseUrl || process.env.BHARATVOICEAI_URL || 'http://localhost:8000').replace(/\/+$/, '');
    this.apiKey = apiKey || process.env.BHARATVOICEAI_API_KEY || 'yoomx-bharatvoiceai-key-secret-2026';
  }

  private get headers(): Record<string, string> {
    return {
      'Content-Type': 'application/json',
      'X-API-Key': this.apiKey,
    };
  }

  /**
   * Health check for BharatVoiceAI service
   */
  async checkHealth(): Promise<{ available: boolean; status?: string; error?: string }> {
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 3000);
      const res = await fetch(`${this.baseUrl}/health/live`, {
        signal: controller.signal,
      });
      clearTimeout(timeout);

      if (res.ok) {
        const data = (await res.json().catch(() => ({ status: 'alive' }))) as { status?: string };
        return { available: true, status: data.status || 'ok' };
      }
      return { available: false, error: `HTTP ${res.status}` };
    } catch (err: any) {
      return { available: false, error: err.message };
    }
  }

  /**
   * Transcribe an audio chunk (Speech-to-Text with auto Language Detection)
   */
  async transcribe(
    audioBuffer: Buffer,
    mimeType?: string,
    forcedLang?: string,
  ): Promise<ASRResult | null> {
    const start = Date.now();
    try {
      const audioBase64 = audioBuffer.toString('base64');
      const format = mimeType?.includes('wav') ? 'wav' : 'opus';

      console.log(`[BharatVoiceAI] ASR request (${audioBuffer.length} bytes, format: ${format})`);

      const payload = {
        audio_base64: audioBase64,
        lang: forcedLang || undefined,
        audio_format: format,
        consent_given: true,
        backend: 'auto',
      };

      const res = await fetch(`${this.baseUrl}/v1/asr`, {
        method: 'POST',
        headers: this.headers,
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => '');
        console.error(`[BharatVoiceAI] ASR request failed with status ${res.status}: ${errText}`);
        return null;
      }

      const data = (await res.json()) as any;
      const duration = Date.now() - start;

      console.log(
        `[BharatVoiceAI] ASR response in ${duration}ms: "${data.transcript}" (detected: ${data.lang_detected}, conf: ${data.confidence})`,
      );

      return {
        transcript: data.transcript || '',
        confidence: typeof data.confidence === 'number' ? data.confidence : 0.9,
        lang_detected: data.lang_detected || 'en',
        processing_ms: duration,
      };
    } catch (err: any) {
      console.error('[BharatVoiceAI] ASR request exception:', err.message);
      return null;
    }
  }

  /**
   * Machine Translation between Indian languages & English
   */
  async translate(text: string, srcLang: string, tgtLang: string): Promise<TranslationResult | null> {
    if (!text || !text.trim()) {
      return { translation: '', confidence: 1.0, src_lang: srcLang, tgt_lang: tgtLang };
    }

    if (srcLang.toLowerCase() === tgtLang.toLowerCase()) {
      return { translation: text, confidence: 1.0, src_lang: srcLang, tgt_lang: tgtLang };
    }

    const start = Date.now();
    try {
      console.log(`[BharatVoiceAI] translation request: "${text}" (${srcLang} -> ${tgtLang})`);

      const payload = {
        text: text.trim(),
        src_lang: srcLang,
        tgt_lang: tgtLang,
        backend: 'auto',
      };

      const res = await fetch(`${this.baseUrl}/v1/translate`, {
        method: 'POST',
        headers: this.headers,
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => '');
        console.error(`[BharatVoiceAI] Translation failed (${res.status}): ${errText}`);
        return null;
      }

      const data = (await res.json()) as any;
      const duration = Date.now() - start;

      console.log(`[BharatVoiceAI] translation response in ${duration}ms: "${data.translation}"`);

      return {
        translation: data.translation || text,
        confidence: typeof data.confidence === 'number' ? data.confidence : 0.85,
        src_lang: srcLang,
        tgt_lang: tgtLang,
        processing_ms: duration,
      };
    } catch (err: any) {
      console.error('[BharatVoiceAI] translation exception:', err.message);
      return null;
    }
  }
}
