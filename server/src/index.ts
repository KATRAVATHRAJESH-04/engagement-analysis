import http from 'http';
import express from 'express';
import cors from 'cors';
import { Server as SocketIOServer } from 'socket.io';
import path from 'path';

import { registerEngagementHandler } from './socket/engagementHandler';
import { createEngagementRouter } from './routes/engagement';
import { EngagementService } from './services/EngagementService';
import { BharatVoiceAIClient } from './services/bharatVoiceAI/bharatVoiceAIClient';
import { registerLanguageBarrierHandler } from './socket/languageBarrierHandler';

try {
  (process as any).loadEnvFile?.();
} catch {}
try {
  (process as any).loadEnvFile?.(path.resolve(__dirname, '../.env'));
} catch {}
try {
  (process as any).loadEnvFile?.(path.resolve(__dirname, '../../.env'));
} catch {}

const PORT = parseInt(process.env.PORT || '4000', 10);
const CLIENT_URL = process.env.CLIENT_URL || 'http://localhost:3000';

async function bootstrap() {
  const app = express();
  const server = http.createServer(app);

  app.use(cors({ origin: '*', credentials: true }));
  app.use(express.json({ limit: '25mb' }));

  const engagementUrl = process.env.ENGAGEMENT_AI_URL || 'http://localhost:8002';
  const engagementKey = process.env.ENGAGEMENT_AI_KEY;
  const engagementService = new EngagementService(engagementUrl, engagementKey);
  const engStatus = await engagementService.isAvailable();

  if (engStatus.available) {
    console.log(
      `✅ [Engagement AI] Connected to service at ${engagementUrl} (Model Loaded: ${engStatus.modelLoaded})`,
    );
  } else {
    console.warn(
      `⚠️ [Engagement AI] Service at ${engagementUrl} unavailable. Operating in MODEL_NOT_TRAINED fallback mode.`,
    );
  }

  const bharatVoiceAIUrl = process.env.BHARATVOICEAI_URL || 'http://localhost:8000';
  const bharatVoiceAIKey = process.env.BHARATVOICEAI_API_KEY;
  const bharatVoiceAIClient = new BharatVoiceAIClient(bharatVoiceAIUrl, bharatVoiceAIKey);
  const bvStatus = await bharatVoiceAIClient.checkHealth();

  if (bvStatus.available) {
    console.log(`✅ [BharatVoiceAI] Connected to service at ${bharatVoiceAIUrl}`);
  } else {
    console.warn(
      `⚠️ [BharatVoiceAI] Service at ${bharatVoiceAIUrl} not yet available (${bvStatus.error || 'offline'}).`,
    );
  }

  const io = new SocketIOServer(server, {
    cors: {
      origin: '*',
      methods: ['GET', 'POST'],
    },
    maxHttpBufferSize: 1e7,
  });

  io.on('connection', (socket) => {
    registerEngagementHandler(io, socket, engagementService);
    registerLanguageBarrierHandler(io, socket, bharatVoiceAIClient);
  });

  app.use('/api/engagement', createEngagementRouter(engagementService));

  app.get('/health', async (_req, res) => {
    const [engCheck, bvCheck] = await Promise.all([
      engagementService.isAvailable(),
      bharatVoiceAIClient.checkHealth(),
    ]);

    res.json({
      status: 'ok',
      engagementAvailable: engCheck.available,
      engagementModelLoaded: engCheck.modelLoaded,
      bharatVoiceAIAvailable: bvCheck.available,
      timestamp: new Date().toISOString(),
    });
  });

  server.listen(PORT, () => {
    console.log(`🚀 VidConf Backend Server running on port ${PORT}`);
    console.log(`📡 Socket.IO server ready for connections from ${CLIENT_URL}`);
  });
}

bootstrap().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
