import { describe, expect, it } from 'vitest'
import combined from '../../../evaluation/results/combined_w5_20261126/metrics.json'
import retrained from '../../../evaluation/results/combined_w5_20261126_laya_retrained/metrics.json'
import humanW5 from '../../../evaluation/results/human_labeled_w5/model_comparison.json'
import { BEST, METRICS, MODELS, type Scores } from './presentation'

const c = combined.results
const laya = c.pretrained_bot_laya.human_only.test
const hw5 = (name: string) => humanW5.models.find((m) => m.model === name)!.test
const SOURCES: Record<string, Scores & { n: number }> = {
  laya,
  'laya-1': c.learned_behavior_laya.human_only.test,
  'laya-4': retrained.results.learned_behavior_laya_retrained.human_only.test,
  distilroberta: hw5('distilroberta'),
  local_llm: hw5('local_llm'),
  semantic: c.semantic_space.human_only.test,
  svm: c.linear_svm.human_only.test,
  logreg: c.logistic_regression.human_only.test,
  mlp: c.neural_net_mlp.human_only.test,
  neutral: laya.majority_class_baseline,
}

describe('presentation scores', () => {
  it('covers every source once', () => {
    expect(MODELS.map((m) => m.id).sort()).toEqual(Object.keys(SOURCES).sort())
  })
  it.each(MODELS)('$name matches the evaluation results', ({ id, scores }) => {
    expect(SOURCES[id].n).toBe(214)
    // Within rounding to three decimals.
    for (const { key } of METRICS) expect(Math.abs(scores[key] - SOURCES[id][key])).toBeLessThanOrEqual(0.0005001)
  })
  it('marks the highest score per metric', () => {
    expect(BEST).toEqual({ balanced_accuracy: 0.373, macro_f1: 0.316, cohen_kappa: 0.262 })
  })
})
