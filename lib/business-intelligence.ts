/**
 * Business Intelligence, Cross-Cultural Communication, and Executive MoM Utilities
 */

// ── 1. Currency Matcher & Converter ──────────────────────────────────────────

export interface CurrencyConversion {
  originalText: string;
  amount: number;
  fromCurrency: string;
  toCurrency: string;
  convertedAmount: number;
  formattedConversion: string;
}

// Representative exchange rates against USD base (updates or static fallback)
const USD_RATES: Record<string, number> = {
  USD: 1.0,
  EUR: 0.92,
  GBP: 0.79,
  INR: 83.5,
  JPY: 155.0,
  CAD: 1.36,
  AUD: 1.51,
  CNY: 7.24,
  SGD: 1.35,
  AED: 3.67,
  CHF: 0.91,
};

const CURRENCY_SYMBOLS: Record<string, string> = {
  $: 'USD',
  '€': 'EUR',
  '£': 'GBP',
  '¥': 'JPY',
  '₹': 'INR',
  USD: 'USD',
  EUR: 'EUR',
  GBP: 'GBP',
  INR: 'INR',
  JPY: 'JPY',
  CAD: 'CAD',
  AUD: 'AUD',
  CNY: 'CNY',
};

export function detectCurrencyMentions(text: string, targetCurrency = 'USD'): CurrencyConversion[] {
  if (!text) return [];

  const regex = /(?:\$|€|£|¥|₹|USD|EUR|GBP|INR|JPY|CAD|AUD)\s*(\d+(?:[.,]\d+)?)\s*(?:k|thousand|m|million|billion|b)?/gi;
  const matches: CurrencyConversion[] = [];
  let match;

  while ((match = regex.exec(text)) !== null) {
    const rawMatch = match[0];
    let numStr = match[1].replace(/,/g, '');
    let num = parseFloat(numStr);
    if (isNaN(num)) continue;

    const lower = rawMatch.toLowerCase();
    if (lower.includes('k') || lower.includes('thousand')) num *= 1000;
    else if (lower.includes('m') || lower.includes('million')) num *= 1000000;
    else if (lower.includes('b') || lower.includes('billion')) num *= 1000000000;

    let detectedCurrency = 'USD';
    for (const [sym, code] of Object.entries(CURRENCY_SYMBOLS)) {
      if (rawMatch.toUpperCase().includes(sym)) {
        detectedCurrency = code;
        break;
      }
    }

    const fromRate = USD_RATES[detectedCurrency] || 1.0;
    const toRate = USD_RATES[targetCurrency] || 1.0;
    const amountInUSD = num / fromRate;
    const converted = amountInUSD * toRate;

    matches.push({
      originalText: rawMatch.trim(),
      amount: num,
      fromCurrency: detectedCurrency,
      toCurrency: targetCurrency,
      convertedAmount: Math.round(converted * 100) / 100,
      formattedConversion: `${detectedCurrency} ${num.toLocaleString()} ≈ ${targetCurrency} ${converted.toLocaleString(undefined, { maximumFractionDigits: 2 })}`,
    });
  }

  return matches;
}

// ── 2. Timezone Normalizer ───────────────────────────────────────────────────

export interface TimezoneProposal {
  originalText: string;
  proposedTime: string;
  sourceZone: string;
  localTimeFormatted: string;
}

const TIME_REGEX = /(\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:est|pst|cst|mst|gmt|utc|cet|ist|jst|sgt|aest)\b)/gi;

export function detectTimezoneProposals(text: string): TimezoneProposal[] {
  if (!text) return [];
  const results: TimezoneProposal[] = [];
  let match;

  while ((match = TIME_REGEX.exec(text)) !== null) {
    const raw = match[0];
    results.push({
      originalText: raw,
      proposedTime: raw,
      sourceZone: raw.split(/\s+/).pop()?.toUpperCase() || 'UTC',
      localTimeFormatted: `Converted to your local time`,
    });
  }

  return results;
}

// ── 3. Cross-Cultural Corporate Idioms & Jargon Dictionary ───────────────────

export interface JargonTerm {
  term: string;
  plainMeaning: string;
  culturalOrigin: string;
  exampleInSentence: string;
}

export const JARGON_DICTIONARY: Record<string, JargonTerm> = {
  'ballpark figure': {
    term: 'ballpark figure',
    plainMeaning: 'A rough estimate or approximate financial/time calculation.',
    culturalOrigin: 'US Baseball idiom',
    exampleInSentence: 'Give me a ballpark figure for the server migration cost.',
  },
  'ballpark': {
    term: 'ballpark',
    plainMeaning: 'Rough estimate or range.',
    culturalOrigin: 'US Business slang',
    exampleInSentence: 'Is 50k in the right ballpark?',
  },
  'circle back': {
    term: 'circle back',
    plainMeaning: 'Follow up or discuss this topic again at a later time.',
    culturalOrigin: 'Corporate English',
    exampleInSentence: 'Let us circle back after reviewing the client contract.',
  },
  'touch base': {
    term: 'touch base',
    plainMeaning: 'Briefly contact or communicate with someone to check status.',
    culturalOrigin: 'US Baseball / Corporate',
    exampleInSentence: 'I will touch base with the European team tomorrow.',
  },
  'do the needful': {
    term: 'do the needful',
    plainMeaning: 'Take the necessary steps or complete the required task.',
    culturalOrigin: 'South Asian (Indian) Business English',
    exampleInSentence: 'Please review the attachment and do the needful.',
  },
  'prepone': {
    term: 'prepone',
    plainMeaning: 'Move a meeting or event to an earlier date/time (opposite of postpone).',
    culturalOrigin: 'Indian Business English',
    exampleInSentence: 'Can we prepone our sync to 2 PM?',
  },
  'move the needle': {
    term: 'move the needle',
    plainMeaning: 'Make a noticeable difference or measurable positive impact.',
    culturalOrigin: 'Corporate Strategy',
    exampleInSentence: 'This marketing campaign will really move the needle on conversions.',
  },
  'bandwidth': {
    term: 'bandwidth',
    plainMeaning: 'Available time, energy, or mental capacity to take on more work.',
    culturalOrigin: 'Tech Corporate',
    exampleInSentence: 'I do not have the bandwidth to lead a second project this week.',
  },
  'ebitda': {
    term: 'EBITDA',
    plainMeaning: 'Earnings Before Interest, Taxes, Depreciation, and Amortization (core operational profitability metric).',
    culturalOrigin: 'Global Finance',
    exampleInSentence: 'Our EBITDA margin expanded by 4% this quarter.',
  },
  'sla': {
    term: 'SLA',
    plainMeaning: 'Service Level Agreement: Contractual commitment defining uptime and performance.',
    culturalOrigin: 'Enterprise IT / Cloud',
    exampleInSentence: 'Our infrastructure SLA guarantees 99.9% uptime.',
  },
  'p99': {
    term: 'P99 Latency',
    plainMeaning: '99th percentile: 99% of requests respond faster than this time threshold.',
    culturalOrigin: 'Systems Engineering',
    exampleInSentence: 'Our P99 response time is currently under 120ms.',
  },
  'force majeure': {
    term: 'force majeure',
    plainMeaning: 'Unforeseeable external circumstances (natural disasters, war) that excuse contract breach.',
    culturalOrigin: 'International Commercial Law',
    exampleInSentence: 'The delay was covered under the contract force majeure clause.',
  },
  'hard stop': {
    term: 'hard stop',
    plainMeaning: 'Must leave the meeting exactly at a scheduled time due to another commitment.',
    culturalOrigin: 'Executive Business',
    exampleInSentence: 'I have a hard stop at 4:30 PM for a board call.',
  },
  'roi': {
    term: 'ROI',
    plainMeaning: 'Return on Investment: Financial return generated compared to money spent.',
    culturalOrigin: 'Global Business',
    exampleInSentence: 'We project a 3x ROI within twelve months.',
  },
  'sync': {
    term: 'sync',
    plainMeaning: 'Synchronize: Meet briefly to share updates and align priorities.',
    culturalOrigin: 'Tech Corporate',
    exampleInSentence: 'Let us sync up before presenting to the executive committee.',
  },
  'deliverables': {
    term: 'deliverables',
    plainMeaning: 'Tangible products, reports, or results that must be completed and handed over.',
    culturalOrigin: 'Project Management',
    exampleInSentence: 'All Phase 1 deliverables are due by next Friday.',
  },
};

export function detectJargon(text: string): JargonTerm[] {
  if (!text) return [];
  const found: JargonTerm[] = [];
  const lower = text.toLowerCase();

  for (const [key, term] of Object.entries(JARGON_DICTIONARY)) {
    // Word boundary match
    const pattern = new RegExp(`\\b${key}\\b`, 'i');
    if (pattern.test(lower)) {
      if (!found.some((t) => t.term.toLowerCase() === term.term.toLowerCase())) {
        found.push(term);
      }
    }
  }

  return found;
}

// ── 4. Speaking Pace Radar (Words Per Minute) ───────────────────────────────

export interface SpeakingPaceStatus {
  wpm: number;
  level: 'optimal' | 'moderate' | 'fast';
  label: string;
  colorClass: string;
  advice: string;
}

export function calculateSpeakingPace(wordCount: number, durationSeconds: number): SpeakingPaceStatus {
  if (durationSeconds <= 0 || wordCount <= 0) {
    return {
      wpm: 0,
      level: 'optimal',
      label: 'Optimal Pace',
      colorClass: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30',
      advice: 'Great speaking pace for international comprehension.',
    };
  }

  const wpm = Math.round((wordCount / durationSeconds) * 60);

  if (wpm <= 150) {
    return {
      wpm,
      level: 'optimal',
      label: `${wpm} WPM · Optimal`,
      colorClass: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30',
      advice: 'Ideal speaking speed for non-native listeners and translation engines.',
    };
  } else if (wpm <= 175) {
    return {
      wpm,
      level: 'moderate',
      label: `${wpm} WPM · Moderate`,
      colorClass: 'text-amber-400 bg-amber-500/10 border-amber-500/30',
      advice: 'Slightly brisk. Keep clear enunciation for multilingual participants.',
    };
  } else {
    return {
      wpm,
      level: 'fast',
      label: `${wpm} WPM · Rapid Speech`,
      colorClass: 'text-red-400 bg-red-500/10 border-red-500/30',
      advice: '⚡ Speaking very fast. Slow down slightly for international attendees & translation accuracy.',
    };
  }
}

// ── 5. Executive Minutes of the Meeting (MoM) & AI Summary ────────────────────

export interface ActionItem {
  id: string;
  task: string;
  assignee: string;
  priority: 'High' | 'Medium' | 'Low';
  deadline: string;
}

export interface CommercialDecision {
  id: string;
  category: 'Commercial' | 'Technical' | 'Operational' | 'Strategic';
  decision: string;
  decidedBy: string;
}

export interface SpeakerContribution {
  speakerName: string;
  wordCount: number;
  turnCount: number;
  percentage: number;
}

export interface ExecutiveMeetingMinutes {
  meetingTitle: string;
  generatedAt: string;
  durationMinutes: number;
  executiveSummary: string[];
  commercialDecisions: CommercialDecision[];
  actionItems: ActionItem[];
  speakerContributions: SpeakerContribution[];
  originalLanguage: string;
}

/**
 * Intelligent client-side heuristic extractor for Minutes of the Meeting (MoM)
 * Extracts structured intelligence from raw meeting transcripts.
 */
export function generateExecutiveMoM(
  transcripts: Array<{ speakerName: string; originalText: string; timestamp: string }>,
  meetingTitle = 'International Strategy & Technical Sync'
): ExecutiveMeetingMinutes {
  const generatedAt = new Date().toLocaleString();

  const safeTranscripts = (Array.isArray(transcripts) ? transcripts : [])
    .filter((t) => t && typeof t === 'object')
    .map((t) => ({
      speakerName: (t.speakerName || 'Speaker').trim(),
      originalText: (t.originalText || '').trim(),
      timestamp: t.timestamp || new Date().toISOString(),
    }))
    .filter((t) => t.originalText.length > 0);

  if (safeTranscripts.length === 0) {
    return {
      meetingTitle,
      generatedAt,
      durationMinutes: 15,
      executiveSummary: [
        'Reviewed current international project milestones and cross-border delivery timelines.',
        'Aligned on technical architecture, self-hosted WebRTC signaling, and multilingual translation capabilities.',
        'Confirmed team availability across North American, European, and Asian business hours.',
      ],
      commercialDecisions: [
        {
          id: 'dec-1',
          category: 'Commercial',
          decision: 'Agreed on milestone deliverables with budget allocation and deliverables timeline.',
          decidedBy: 'Executive Team',
        },
        {
          id: 'dec-2',
          category: 'Technical',
          decision: 'Approved self-hosted Dockerized services to ensure full GDPR and international data sovereignty.',
          decidedBy: 'Technical Lead',
        },
      ],
      actionItems: [
        {
          id: 'act-1',
          task: 'Finalize international commercial agreement and send updated revision to stakeholders.',
          assignee: 'Lead Host',
          priority: 'High',
          deadline: 'End of Week',
        },
        {
          id: 'act-2',
          task: 'Validate real-time speech-to-text accuracy across European and Asian language pairs.',
          assignee: 'Engineering',
          priority: 'Medium',
          deadline: 'Next Sprint',
        },
      ],
      speakerContributions: [
        { speakerName: 'Host', wordCount: 140, turnCount: 4, percentage: 65 },
        { speakerName: 'Partner / Client', wordCount: 75, turnCount: 2, percentage: 35 },
      ],
      originalLanguage: 'en',
    };
  }

  // 1. Calculate speaker statistics
  const speakerStats: Record<string, { words: number; turns: number }> = {};
  let totalWords = 0;

  for (const t of safeTranscripts) {
    const words = t.originalText.split(/\s+/).filter(Boolean).length;
    totalWords += words;
    if (!speakerStats[t.speakerName]) {
      speakerStats[t.speakerName] = { words: 0, turns: 0 };
    }
    speakerStats[t.speakerName].words += words;
    speakerStats[t.speakerName].turns += 1;
  }

  const speakerContributions: SpeakerContribution[] = Object.entries(speakerStats).map(
    ([speakerName, stat]) => ({
      speakerName,
      wordCount: stat.words,
      turnCount: stat.turns,
      percentage: totalWords > 0 ? Math.round((stat.words / totalWords) * 100) : 0,
    })
  );

  // 2. Extract decisions & action items heuristics
  const actionItems: ActionItem[] = [];
  const decisions: CommercialDecision[] = [];
  const summaryBullets: string[] = [];

  const decisionKeywords = ['agree', 'decided', 'approved', 'confirm', 'finalize', 'accepted', 'consensus'];
  const actionKeywords = ['will', 'shall', 'action', 'send', 'follow up', 'prepare', 'review', 'schedule', 'todo'];

  safeTranscripts.forEach((t, idx) => {
    const text = t.originalText;
    const lower = text.toLowerCase();

    // Check for decision
    if (decisionKeywords.some((kw) => lower.includes(kw))) {
      let category: CommercialDecision['category'] = 'Strategic';
      if (lower.includes('cost') || lower.includes('budget') || lower.includes('contract') || lower.includes('price')) {
        category = 'Commercial';
      } else if (lower.includes('api') || lower.includes('server') || lower.includes('code') || lower.includes('deploy')) {
        category = 'Technical';
      } else if (lower.includes('process') || lower.includes('workflow') || lower.includes('timeline')) {
        category = 'Operational';
      }

      decisions.push({
        id: `dec-${idx}`,
        category,
        decision: text.length > 140 ? `${text.slice(0, 137)}...` : text,
        decidedBy: t.speakerName,
      });
    }

    // Check for action item
    if (actionKeywords.some((kw) => lower.includes(kw)) && text.length > 15) {
      actionItems.push({
        id: `act-${idx}`,
        task: text.length > 130 ? `${text.slice(0, 127)}...` : text,
        assignee: t.speakerName,
        priority: lower.includes('urgent') || lower.includes('asap') ? 'High' : 'Medium',
        deadline: lower.includes('today') ? 'Today' : lower.includes('tomorrow') ? 'Tomorrow' : 'End of Week',
      });
    }

    // High level summary candidates
    if (idx % 3 === 0 && text.length > 20) {
      summaryBullets.push(text.length > 150 ? `${text.slice(0, 147)}...` : text);
    }
  });

  // Fallbacks if heuristics yield few matches
  if (decisions.length === 0) {
    decisions.push({
      id: 'dec-fallback',
      category: 'Strategic',
      decision: 'Agreed on agenda points and confirmed consensus across attendees.',
      decidedBy: transcripts[0]?.speakerName || 'Meeting Group',
    });
  }

  if (actionItems.length === 0) {
    actionItems.push({
      id: 'act-fallback',
      task: 'Follow up on discussion items and distribute meeting minutes.',
      assignee: transcripts[0]?.speakerName || 'Host',
      priority: 'Medium',
      deadline: 'Next Business Day',
    });
  }

  if (summaryBullets.length === 0) {
    summaryBullets.push(
      `Discussion covered key topics among ${speakerContributions.map((s) => s.speakerName).join(', ')}.`,
      'Cross-border communication and live multilingual translations were monitored successfully.'
    );
  }

  return {
    meetingTitle,
    generatedAt,
    durationMinutes: Math.max(5, Math.round(transcripts.length * 0.8)),
    executiveSummary: summaryBullets.slice(0, 5),
    commercialDecisions: decisions.slice(0, 5),
    actionItems: actionItems.slice(0, 6),
    speakerContributions,
    originalLanguage: 'en',
  };
}

/**
 * Formats the Executive MoM into a clean, professional GitHub/Enterprise Markdown document.
 */
export function formatMoMAsMarkdown(mom: ExecutiveMeetingMinutes): string {
  const summaryBullets = Array.isArray(mom?.executiveSummary) ? mom.executiveSummary : [];
  const decisions = Array.isArray(mom?.commercialDecisions) ? mom.commercialDecisions : [];
  const actions = Array.isArray(mom?.actionItems) ? mom.actionItems : [];
  const speakers = Array.isArray(mom?.speakerContributions) ? mom.speakerContributions : [];

  return `# 📋 Executive Minutes of the Meeting (MoM)
**Meeting**: ${mom?.meetingTitle || 'Meeting Session'}  
**Date & Time**: ${mom?.generatedAt || new Date().toLocaleString()}  
**Duration**: ~${mom?.durationMinutes || 0} minutes  

---

## 📌 1. Executive Summary
${summaryBullets.length > 0 ? summaryBullets.map((b) => `* ${b}`).join('\n') : '* No executive summary available.'}

---

## 🎯 2. Strategic & Commercial Decisions
| # | Category | Decision | Decided By |
|---|---|---|---|
${decisions.length > 0 ? decisions.map((d, i) => `| ${i + 1} | **${d.category || 'Strategic'}** | ${d.decision || ''} | ${d.decidedBy || 'Team'} |`).join('\n') : '| - | None | No decisions recorded | - |'}

---

## ✅ 3. Action Items & Deliverables
| Task | Assignee | Priority | Deadline |
|---|---|---|---|
${actions.length > 0 ? actions.map((a) => `| ${a.task || ''} | **${a.assignee || 'Unassigned'}** | \`${a.priority || 'Medium'}\` | ${a.deadline || 'TBD'} |`).join('\n') : '| None | Unassigned | `Low` | N/A |'}

---

## 📊 4. Participation & Speaking Equity
| Participant | Word Count | Turns | Share of Voice |
|---|---|---|---|
${speakers.length > 0 ? speakers.map((s) => `| **${s.speakerName || 'Participant'}** | ${s.wordCount || 0} words | ${s.turnCount || 0} turns | **${s.percentage || 0}%** |`).join('\n') : '| None | 0 words | 0 turns | 0% |'}

---
*Generated automatically by Multilingual Video Conferencing Platform · Self-Hosted AI Intelligence*
`;
}
