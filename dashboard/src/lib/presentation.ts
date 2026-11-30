/**
 * Human-only held-out scores (n = 214) shown in the deck. presentation.test.ts checks them
 * against evaluation/results, so the deck doesn't have to bundle those large files.
 */
export const METRICS = [
  { key: 'accuracy', name: 'Accuracy' },
  { key: 'balanced_accuracy', name: 'Balanced acc.' },
  { key: 'macro_f1', name: 'Macro-F1' },
  { key: 'cohen_kappa', name: 'Kappa' },
] as const

export type Scores = Record<(typeof METRICS)[number]['key'], number>

export type ModelRow = { id: string; name: string; scores: Scores }

const row = (id: string, name: string, accuracy: number, balanced_accuracy: number, macro_f1: number, cohen_kappa: number): ModelRow =>
  ({ id, name, scores: { accuracy, balanced_accuracy, macro_f1, cohen_kappa } })

/** The checkpoint the bot and the Try model page use. */
export const DEMO_MODEL = 'laya'

export const MODELS: ModelRow[] = [
  row('laya', 'Laya', 0.626, 0.373, 0.316, 0.262),
  row('laya-1', 'Laya + 1 epoch', 0.659, 0.331, 0.305, 0.228),
  row('laya-4', 'Laya + 4 epochs', 0.654, 0.322, 0.275, 0.171),
  row('semantic', 'Semantic space', 0.706, 0.138, 0.133, 0.045),
  row('svm', 'Linear SVM', 0.771, 0.141, 0.124, -0.01),
  row('logreg', 'Logistic regression', 0.78, 0.143, 0.125, 0),
  row('mlp', 'Neural network (MLP)', 0.78, 0.143, 0.125, 0),
  row('neutral', 'Always guess neutral', 0.78, 0.143, 0.125, 0),
]

/** Best score per metric; ties share it. */
export const BEST = Object.fromEntries(
  METRICS.map(({ key }) => [key, Math.max(...MODELS.map((m) => m.scores[key]))]),
) as Scores
