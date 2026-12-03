import { describe, expect, it } from 'vitest'
import combined from '../../../evaluation/results/combined_w5_20261126/metrics.json'
import retrained from '../../../evaluation/results/combined_w5_20261126_laya_retrained/metrics.json'
import humanW5 from '../../../evaluation/results/human_labeled_w5/model_comparison.json'
import stats from '../../../evaluation/results/presentation_w5/stats.json'
import { LABELS } from './emotions'
import {
  AGREEMENT, BEST, LABELED, LATENCY, LAYA_ERRORS, LAYA_F1, METRICS, MODELS, TAU, TEST, type Scores,
} from './presentation'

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

/** Within rounding to `digits` decimals. */
const near = (shown: number, actual: number, digits = 3) =>
  expect(Math.abs(shown - actual)).toBeLessThanOrEqual(0.5 * 10 ** -digits + 1e-9)

describe('presentation scores', () => {
  it('covers every source once', () => {
    expect(MODELS.map((m) => m.id).sort()).toEqual(Object.keys(SOURCES).sort())
  })
  it.each(MODELS)('$name matches the evaluation results', ({ id, scores }) => {
    expect(SOURCES[id].n).toBe(214)
    for (const { key } of METRICS) near(scores[key], SOURCES[id][key])
  })
  it('marks the highest score per metric', () => {
    expect(BEST).toEqual({ balanced_accuracy: 0.373, macro_f1: 0.316, cohen_kappa: 0.262 })
  })
})

describe('presentation stats', () => {
  it('shows the labeled set', () => {
    expect(LABELED.messages).toBe(stats.braylon_labels.n)
    expect(LABELED.conversations).toBe(stats.braylon_labels.conversations)
    expect(LABELED.counts).toEqual(stats.braylon_labels.counts)
    expect(Object.keys(LABELED.counts)).toEqual([...LABELS])
  })
  it('shows the test set', () => {
    expect(TEST.messages).toBe(stats.test.n)
    expect(TEST.conversations).toBe(stats.laya_macro_f1.groups)
    near(TEST.neutralPct, (100 * stats.test.counts.neutral) / stats.test.n, 0)
  })
  it("shows Laya's interval and errors", () => {
    near(LAYA_F1.value, stats.laya_macro_f1.value)
    near(LAYA_F1.low, stats.laya_macro_f1.low_95)
    near(LAYA_F1.high, stats.laya_macro_f1.high_95)
    expect(LAYA_ERRORS.total).toBe(stats.laya_errors.n)
    expect(Object.fromEntries(LAYA_ERRORS.categories.map((e) => [e.id, e.count]))).toEqual(stats.laya_errors.categories)
    expect(Object.fromEntries(LAYA_ERRORS.categories.map((e) => [e.id, e.testMessages]))).toEqual(stats.laya_errors.test_messages)
  })
  it('shows measured latency', () => {
    const measured: Record<string, number> = stats.latency_ms
    expect(LATENCY.map((l) => l.id).sort()).toEqual(Object.keys(measured).sort())
    for (const { id, ms } of LATENCY) near(ms, measured[id], ms < 1 ? 2 : 0)
  })
  it('shows agreement', () => {
    const a = stats.agreement
    expect(AGREEMENT.messages).toBe(a.human.n)
    near(AGREEMENT.people.kappa, a.human.mean_kappa)
    near(AGREEMENT.people.percent, a.human.pairs[0].percent, 0)
    expect(AGREEMENT.models.map((m) => m.id).sort()).toEqual(a.models.map((m) => m.model).sort())
    for (const m of AGREEMENT.models) {
      const actual = a.models.find((x) => x.model === m.id)!
      expect(actual.n).toBe(a.human.n)
      near(m.kappa, actual.mean_kappa)
    }
  })
  it('shows the τ curve', () => {
    const t = stats.laya_tau
    expect(TAU.messages).toBe(t.messages)
    near(TAU.peopleNeutralPct, t.human_neutral_pct, 0)
    near(TAU.chosen.tau, t.selected.tau, 2)
    near(TAU.chosen.macroF1, t.selected.macro_f1, 2)
    near(TAU.best.tau, t.best_macro_f1.tau, 2)
    near(TAU.best.macroF1, t.best_macro_f1.macro_f1, 2)
    near(TAU.tableTau, stats.table_tau, 2)
    expect(TAU.points).toHaveLength(t.points.length)
    TAU.points.forEach(([tau, neutralPct, macroF1], i) => {
      near(tau, t.points[i].tau, 2)
      near(neutralPct, t.points[i].neutral_pct, 1)
      near(macroF1, t.points[i].macro_f1)
    })
  })
})
