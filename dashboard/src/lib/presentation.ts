/**
 * Human-only held-out scores (n = 214) shown in the deck. presentation.test.ts checks them
 * against evaluation/results, so the deck doesn't have to bundle those large files.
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

export const MODELS: ModelRow[] = [
  row('laya', 'Laya', 0.373, 0.316, 0.262),
  row('laya-1', 'Laya + 1 epoch', 0.331, 0.305, 0.228),
  row('laya-4', 'Laya + 4 epochs', 0.322, 0.275, 0.171),
  row('distilroberta', 'DistilRoBERTa-Emotion', 0.206, 0.202, 0.09),
  row('local_llm', 'Zero-shot LLM', 0.177, 0.178, 0.083),
  row('semantic', 'Semantic space', 0.138, 0.133, 0.045),
  row('svm', 'Linear SVM', 0.141, 0.124, -0.01),
  row('logreg', 'Logistic regression', 0.143, 0.125, 0),
  row('mlp', 'Neural network (MLP)', 0.143, 0.125, 0),
  row('neutral', 'Always guess neutral', 0.143, 0.125, 0),
]

/**
 * Kappa between our own labelers, the benchmark for the models. null shows "TBD": every label so
 * far has one labeler. Once several people label the same 214 test messages, set it to
 * `human.mean_kappa` from `pixi run eval-agreement` and update the wording on both slides.
 * Steps: .claude/skills/comparing-agreement/SKILL.md
 */
export const TEAM_AGREEMENT: number | null = null

/** Best model score per metric; ties share it. */
export const BEST = Object.fromEntries(
  METRICS.map(({ key }) => [key, Math.max(...MODELS.map((m) => m.scores[key]))]),
) as Scores
