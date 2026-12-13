/**
 * server/src/services/EngagementService.ts
 * Communicates with the Python FastAPI Video-Only Engagement AI Service at ENGAGEMENT_AI_URL (:8002).
 * Handles batching, timeouts, fallback if ML service is down, and API key auth.
 * Strictly adheres to the No-Fake Rule: returns null engagementScore on fallback.
 */

import {
  EngagementBatchRequest,
  EngagementBatchResponse,
  ParticipantPrediction,
} from '../types/engagement';

const ENGAGEMENT_AI_URL = process.env.ENGAGEMENT_AI_URL || 'http://127.0.0.1:8002';
const ENGAGEMENT_AI_KEY = process.env.ENGAGEMENT_AI_KEY || 'change-me-in-production';
const REQUEST_TIMEOUT_MS = 3500; // 3.5 seconds max per batch

export class EngagementService {
  private serviceUrl: string;
  private apiKey: string;

  constructor(serviceUrl: string = ENGAGEMENT_AI_URL, apiKey?: string) {
    this.serviceUrl = serviceUrl || ENGAGEMENT_AI_URL;
    this.apiKey = apiKey || ENGAGEMENT_AI_KEY;
  }

  /**
   * Health and model readiness check
   */
  async isAvailable(): Promise<{ available: boolean; modelLoaded: boolean; modelVersion: string }> {
    try {
      const res = await fetch(`${this.serviceUrl}/health`, {
        signal: AbortSignal.timeout(3000),
      });
      if (!res.ok) {
        return { available: false, modelLoaded: false, modelVersion: 'none' };
      }
      const data = (await res.json()) as {
        status: string;
        modelLoaded: boolean;
        modelVersion: string;
      };
      return {
        available: data.status === 'ok',
        modelLoaded: Boolean(data.modelLoaded),
        modelVersion: data.modelVersion || 'none',
      };
    } catch {
      return { available: false, modelLoaded: false, modelVersion: 'none' };
    }
  }

  /**
   * Predict engagement for a batch of participants
   */
  async predictEngagement(batch: EngagementBatchRequest): Promise<EngagementBatchResponse> {
    if (!batch.participants || batch.participants.length === 0) {
      return {
        meetingId: batch.meetingId,
        predictions: [],
        inferenceLatencyMs: 0,
        modelLoaded: false,
        modelVersion: 'none',
      };
    }

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };
      if (this.apiKey) {
        headers['X-API-Key'] = this.apiKey;
      }

      const response = await fetch(`${this.serviceUrl}/predict-engagement`, {
        method: 'POST',
        headers,
        body: JSON.stringify(batch),
        signal: controller.signal,
      });

      clearTimeout(timeout);

      if (!response.ok) {
        const errText = await response.text();
        console.warn(`[EngagementService] ML Service returned status ${response.status}: ${errText}`);
        return this.createFallbackResponse(batch, 'error');
      }

      const data = (await response.json()) as EngagementBatchResponse;
      return data;
    } catch (err) {
      clearTimeout(timeout);
      const isAbort = (err as Error)?.name === 'AbortError';
      if (isAbort) {
        console.warn('[EngagementService] ML Service call timed out after 3.5s — falling back gracefully.');
      } else {
        console.warn('[EngagementService] ML Service unavailable:', (err as Error).message);
      }
      return this.createFallbackResponse(batch, 'MODEL_NOT_LOADED');
    }
  }

  /**
   * Graceful fallback when ML service is offline or model is not loaded yet.
   * CRITICAL NO-FAKE RULE: All engagement scores and levels must be NULL.
   */
  private createFallbackResponse(
    batch: EngagementBatchRequest,
    status: 'MODEL_NOT_LOADED' | 'error',
  ): EngagementBatchResponse {
    const predictions: ParticipantPrediction[] = batch.participants.map((p) => ({
      participantId: p.participantId,
      timestamp: p.timestamp || new Date().toISOString(),
      status,
      engagementScore: null,
      engagementLevel: null,
      confidence: null,
      classProbabilities: null,
      modelVersion: 'none',
    }));

    return {
      meetingId: batch.meetingId,
      predictions,
      inferenceLatencyMs: 0,
      modelLoaded: false,
      modelVersion: 'none',
    };
  }
}
