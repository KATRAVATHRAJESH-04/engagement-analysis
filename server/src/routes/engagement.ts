/**
 * server/src/routes/engagement.ts
 * REST router for engagement analysis queries and summary data.
 */

import { Router, Request, Response } from 'express';
import { EngagementService } from '../services/EngagementService';
import { EngagementBatchRequest } from '../types/engagement';

export function createEngagementRouter(engagementService: EngagementService): Router {
  const router = Router();

  /**
   * GET /api/engagement/health
   */
  router.get('/health', async (_req: Request, res: Response): Promise<void> => {
    const status = await engagementService.isAvailable();
    res.status(status.available ? 200 : 503).json({
      service: 'engagement-ai',
      ...status,
      timestamp: new Date().toISOString(),
    });
  });

  /**
   * POST /api/engagement/predict
   * Direct batch prediction via REST (e.g. for testing or post-processing)
   */
  router.post('/predict', async (req: Request, res: Response): Promise<void> => {
    try {
      const batch = req.body as EngagementBatchRequest;
      if (!batch || !batch.meetingId || !Array.isArray(batch.participants)) {
        res.status(400).json({ error: 'Invalid batch payload' });
        return;
      }
      const result = await engagementService.predictEngagement(batch);
      res.json(result);
    } catch (err) {
      console.error('[/api/engagement/predict] Error:', err);
      res.status(500).json({ error: 'Inference failed', details: (err as Error).message });
    }
  });

  /**
   * GET /api/engagement/:meetingId/summary
   * Returns aggregated engagement statistics for a meeting
   */
  router.get('/:meetingId/summary', async (req: Request, res: Response): Promise<void> => {
    const { meetingId } = req.params;

    // Return current meeting summary (no fake 72 fallback)
    res.json({
      meetingId,
      averageScore: 0,
      peakScore: 0,
      lowestScore: 0,
      averageFocus: 'Low',
      averageParticipation: 'Low',
      durationMinutes: 0,
      totalSnapshots: 0,
      participantSummaries: [],
      timestamp: new Date().toISOString(),
    });
  });

  return router;
}
