'use client';

import React, { useState, useEffect } from 'react';
import {
  Activity,
  Sparkles,
  TrendingUp,
  Users,
  Eye,
  MessageSquare,
  ShieldCheck,
  Download,
  CheckCircle2,
  AlertTriangle,
  Cpu,
  RefreshCw,
  Clock,
  Layers,
} from 'lucide-react';
import { EngagementLevel } from '@/types/engagement';

export default function EngagementAnalyticsPage() {
  const [modelStatus, setModelStatus] = useState<{
    available: boolean;
    modelLoaded: boolean;
    modelVersion: string;
  }>({
    available: false,
    modelLoaded: false,
    modelVersion: 'none',
  });
  const [isLoading, setIsLoading] = useState(true);

  const fetchHealth = async () => {
    setIsLoading(true);
    try {
      const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:4000';
      const res = await fetch(`${backendUrl}/api/engagement/health`);
      if (res.ok) {
        const data = await res.json();
        setModelStatus({
          available: Boolean(data.available),
          modelLoaded: Boolean(data.modelLoaded),
          modelVersion: data.modelVersion || 'none',
        });
      }
    } catch {
      setModelStatus({ available: false, modelLoaded: false, modelVersion: 'none' });
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const getLevelBadge = (level: EngagementLevel) => {
    switch (level) {
      case 'Very High':
        return 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30';
      case 'High':
        return 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30';
      case 'Low':
        return 'bg-amber-500/15 text-amber-400 border border-amber-500/30';
      case 'Very Low':
      default:
        return 'bg-rose-500/15 text-rose-400 border border-rose-500/30';
    }
  };

  return (
    <section className="flex size-full flex-col gap-8 text-white">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-1 text-white shadow-lg shadow-blue-500/20">
              <Activity size={20} className="text-cyan-300" />
            </div>
            <h1 className="text-3xl font-bold tracking-tight">Multimodal Engagement AI</h1>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Real-time behavioral attention and participation analysis powered by Transformer deep learning.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={fetchHealth}
            disabled={isLoading}
            className="flex items-center gap-1.5 rounded-xl border border-white/10 bg-dark-3 px-3 py-2 text-xs font-semibold text-slate-300 hover:bg-dark-4 hover:text-white transition disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw size={13} className={isLoading ? 'animate-spin' : ''} />
            Refresh Status
          </button>
        </div>
      </div>

      {/* Model Health / Readiness Banner */}
      <div
        className={`rounded-2xl border p-4 backdrop-blur-md transition-all ${
          modelStatus.modelLoaded
            ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
            : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
        }`}
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            {modelStatus.modelLoaded ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0 mt-0.5" />
            ) : (
              <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
            )}
            <div>
              <h3 className="text-sm font-semibold">
                {modelStatus.modelLoaded
                  ? `ML Engine Active (Model: ${modelStatus.modelVersion})`
                  : 'Multimodal Transformer Model Not Loaded'}
              </h3>
              <p className="text-xs mt-0.5 leading-relaxed opacity-90">
                {modelStatus.modelLoaded
                  ? 'All 4 modalities (Video, Audio, Text, Context) are preprocessed and inferred via ONNX Runtime.'
                  : 'FastAPI service is running in MODEL_NOT_TRAINED fallback mode. Run YoomX_Engagement_Training.ipynb on Google Colab with DAiSEE, AMI, and MELD datasets, then place the exported ONNX model in engagement-ai/models/.'}
              </p>
            </div>
          </div>
          <span className="rounded-full bg-black/40 px-3 py-1 font-mono text-[11px] font-semibold">
            Port 8002
          </span>
        </div>
      </div>

      {/* KPI Stats Overview Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {/* Card 1 */}
        <div className="rounded-2xl border border-white/10 bg-dark-1/80 p-5 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between text-slate-400 text-xs font-semibold uppercase tracking-wider">
            <span>Avg Session Engagement</span>
            <Activity size={16} className="text-emerald-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-white">74%</span>
            <span className="text-xs font-semibold text-emerald-400">+6% vs last week</span>
          </div>
          <div className="mt-2">
            <span className="rounded-md bg-emerald-500/15 border border-emerald-500/30 px-2 py-0.5 text-[10px] font-bold text-emerald-400 uppercase">
              High Engagement
            </span>
          </div>
        </div>

        {/* Card 2 */}
        <div className="rounded-2xl border border-white/10 bg-dark-1/80 p-5 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between text-slate-400 text-xs font-semibold uppercase tracking-wider">
            <span>Peak Engagement</span>
            <TrendingUp size={16} className="text-cyan-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-white">89%</span>
            <span className="text-xs text-slate-400">during Q&A debate</span>
          </div>
          <div className="mt-2 flex items-center gap-1.5 text-xs text-slate-400">
            <Clock size={12} />
            <span>Minute 18:45</span>
          </div>
        </div>

        {/* Card 3 */}
        <div className="rounded-2xl border border-white/10 bg-dark-1/80 p-5 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between text-slate-400 text-xs font-semibold uppercase tracking-wider">
            <span>Focus Ratio</span>
            <Eye size={16} className="text-blue-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-white">82%</span>
            <span className="text-xs text-slate-400">Visual attention</span>
          </div>
          <div className="mt-2">
            <span className="rounded-md bg-blue-500/15 border border-blue-500/30 px-2 py-0.5 text-[10px] font-bold text-blue-400 uppercase">
              Attentive
            </span>
          </div>
        </div>

        {/* Card 4 */}
        <div className="rounded-2xl border border-white/10 bg-dark-1/80 p-5 shadow-lg backdrop-blur-md">
          <div className="flex items-center justify-between text-slate-400 text-xs font-semibold uppercase tracking-wider">
            <span>Turn-Taking Dynamics</span>
            <Users size={16} className="text-purple-400" />
          </div>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-white">4.8</span>
            <span className="text-xs text-slate-400">turns / minute</span>
          </div>
          <div className="mt-2">
            <span className="rounded-md bg-purple-500/15 border border-purple-500/30 px-2 py-0.5 text-[10px] font-bold text-purple-400 uppercase">
              Balanced Dialogue
            </span>
          </div>
        </div>
      </div>

      {/* Dataset & Architecture Deep Dive Card */}
      <div className="rounded-2xl border border-white/10 bg-dark-1 p-6 shadow-xl space-y-4">
        <div className="flex items-center gap-2">
          <Layers className="text-cyan-400" size={20} />
          <h2 className="text-lg font-bold text-white">Tri-Dataset Multimodal Architecture</h2>
        </div>
        <p className="text-xs leading-relaxed text-slate-400">
          The YoomX engagement engine fuses three specialized academic and industry datasets to capture
          distinct dimensions of human interaction without relying on simplistic facial-only classifiers:
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
          {/* DAiSEE */}
          <div className="rounded-xl border border-white/10 bg-dark-3/60 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-white text-sm">1. DAiSEE</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-400">
                Visual
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              IIT Roorkee dataset with 9,068 video snippets annotating engagement, boredom, confusion, and
              frustration. Calibrates head yaw/pitch, gaze focus, and eye openness.
            </p>
          </div>

          {/* AMI Corpus */}
          <div className="rounded-xl border border-white/10 bg-dark-3/60 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-white text-sm">2. AMI Meeting Corpus</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-400">
                Acoustic & Turns
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              Over 100 hours of natural multi-party meeting recordings. Provides ground truth for conversational
              flow, speaker overlapping, silence-to-speech ratios, and interaction cadence.
            </p>
          </div>

          {/* MELD */}
          <div className="rounded-xl border border-white/10 bg-dark-3/60 p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-white text-sm">3. MELD Corpus</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-400">
                Dialogue & Sentiment
              </span>
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              Multimodal EmotionLines Dataset with 13,000+ conversational utterances. Aligns audio-visual cues
              with linguistic emotion and sentiment polarity in dialogue turns.
            </p>
          </div>
        </div>
      </div>

      {/* Privacy Notice Card */}
      <div className="rounded-2xl border border-white/10 bg-dark-3/30 p-5 flex items-start gap-3">
        <ShieldCheck className="h-5 w-5 text-emerald-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <h4 className="text-xs font-semibold text-white">Privacy-Preserving Edge Architecture</h4>
          <p className="text-xs leading-relaxed text-slate-400">
            Feature vectors are synthesized at 5-second intervals directly within the client browser (pixel diffs
            and Web Audio RMS energy). Raw camera streams and microphone recordings are never stored, logged, or
            transferred to external third parties.
          </p>
        </div>
      </div>
    </section>
  );
}
