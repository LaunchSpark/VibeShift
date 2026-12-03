import type { Label } from './emotions'

/**
 * Numbers shown in the deck. presentation.test.ts checks them against evaluation/results, so the
 * deck doesn't have to bundle those large files. Regenerate the per-teammate numbers with
 * `pixi run python -m evaluation.presentation_stats`.
 */
export const METRICS = [
  { key: 'balanced_accuracy', name: 'Balanced acc.' },
  { key: 'macro_f1', name: 'Macro-F1' },
  { key: 'cohen_kappa', name: 'Kappa' },
] as const

export type Scores = Record<(typeof METRICS)[number]['key'], number>

export type ModelRow = { id: string; name: string; scores: Scores }

const row = (id: string, name: string, balanced_accuracy: number, macro_f1: number, cohen_kappa: number): ModelRow =>
  ({ id, name, scores: { balanced_accuracy, macro_f1, cohen_kappa } })

/** The checkpoint the bot and the Try model page use. */
export const DEMO_MODEL = 'laya'

/** Held-out test scores (n = 214, Braylon's labels), best first. */
export const MODELS: ModelRow[] = [
  row('laya', 'Laya', 0.373, 0.316, 0.262),
  row('laya-1', 'Laya + 1 epoch', 0.331, 0.305, 0.228),
  row('laya-4', 'Laya + 4 epochs', 0.322, 0.275, 0.171),
  row('distilroberta', 'DistilRoBERTa-Emotion', 0.206, 0.202, 0.09),
  row('local_llm', 'Zero-shot LLM (Qwen 0.5B)', 0.177, 0.178, 0.083),
  row('semantic', 'Semantic space', 0.138, 0.133, 0.045),
  row('svm', 'Linear SVM', 0.141, 0.124, -0.01),
  row('logreg', 'Logistic regression', 0.143, 0.125, 0),
  row('mlp', 'Neural network (MLP)', 0.143, 0.125, 0),
  row('neutral', 'Always guess neutral', 0.143, 0.125, 0),
]

/** Best model score per metric; ties share it. */
export const BEST = Object.fromEntries(
  METRICS.map(({ key }) => [key, Math.max(...MODELS.map((m) => m.scores[key]))]),
) as Scores

/** Braylon's W=5 labels: every message in the human-labeled set. */
export const LABELED = {
  messages: 1127,
  conversations: 51,
  counts: { joy: 74, sadness: 46, anger: 36, fear: 9, disgust: 25, surprise: 60, neutral: 877 } satisfies Record<Label, number>,
}

/** The held-out test set behind the model table. */
export const TEST = { messages: 214, conversations: 10, neutralPct: 78 }

/** Laya's macro-F1 with a 95% interval from resampling whole test conversations. */
export const LAYA_F1 = { value: 0.316, low: 0.263, high: 0.367 }

/** Laya's wrong answers on the test set, sorted with Braylon's error categories. */
export const LAYA_ERRORS = {
  total: 80,
  categories: [
    { id: 'general semantic confusion', name: 'Misread the meaning', count: 41 },
    { id: 'short reply (<= 3 words)', name: 'Short replies (3 words or fewer)', count: 35 },
    { id: 'slang / emoji / shouting', name: 'Slang, emoji or all caps', count: 4 },
  ],
}

/** Mean time to score one message in the evaluation runs, in milliseconds. */
export const LATENCY = [
  { id: 'nrc_emolex', name: 'NRC lexicon', ms: 0.07 },
  { id: 'distilroberta', name: 'DistilRoBERTa', ms: 79 },
  { id: 'local_llm', name: 'Qwen 0.5B', ms: 1447 },
  { id: 'laya', name: 'Laya', ms: 1476 },
]

/**
 * Cohen's kappa on the 270 messages both Braylon and Trey labeled. Models use their top label
 * (no neutral cutoff) and are compared with each person, then averaged. Steps to rerun:
 * .claude/skills/comparing-agreement/SKILL.md
 */
export const AGREEMENT = {
  messages: 270,
  people: { kappa: 0.403, percent: 72 },
  models: [
    { id: 'laya', name: 'Laya', kappa: 0.18 },
    { id: 'distilroberta', name: 'DistilRoBERTa', kappa: 0.064 },
    { id: 'nrc_emolex', name: 'NRC lexicon', kappa: 0.01 },
    { id: 'local_llm', name: 'Zero-shot Qwen 0.5B', kappa: -0.02 },
  ],
}
