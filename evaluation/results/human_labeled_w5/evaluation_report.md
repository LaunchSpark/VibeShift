# W=5 Human-Labeled Evaluation

Model: `j-hartmann/emotion-english-distilroberta-base` (revision `0e1cd914e3d46199ed785853e12b57304e04178b`).

This is an evaluation of one annotator's labels. The annotator and classifier both receive the target plus up to four preceding messages (fewer at conversation start); the target is explicitly marked in model input.

Split: 913 training/calibration rows from 41 conversations; 214 held-out test rows from 10 conversations. Conversation groups do not cross partitions.

Selected tau: **0.766334**. Selection minimizes neutral-ratio difference on train; ties prefer higher balanced accuracy, then Macro-F1, then lower tau. Human neutral rate: 77.77%; model rate at selected tau: 77.77%.

## Held-out results

| Setting | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | Top-2 | Brier | Log loss | Kappa | Human neutral | Predicted neutral | Mean ms/message | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tau = 0 | 0.238 | 0.318 | 0.168 | 0.269 | 0.561 | 0.977 | 2.015 | 0.088 | 78.04% | 15.42% | 78.96 | $0.0000 |
| selected tau | 0.645 | 0.206 | 0.202 | 0.648 | 0.561 | 0.977 | 2.015 | 0.090 | 78.04% | 76.64% | 78.96 | $0.0000 |

Majority-class baseline: **neutral** (test accuracy 0.780).

Conversation-cluster bootstrap 95% intervals at selected tau:

- accuracy: [0.505, 0.781]
- balanced accuracy: [0.150, 0.464]
- macro f1: [0.145, 0.257]
- weighted f1: [0.494, 0.786]
- cohen kappa: [-0.003, 0.264]

The selected tau improves held-out Macro-F1 over the neutral-only majority baseline (0.202 vs 0.125) but has lower accuracy (0.645 vs 0.780). This is the expected tradeoff from matching a minority-aware objective instead of predicting neutral for every message. Top-2, Brier, and log loss use the stored raw probabilities, so they do not change when tau changes.

### Class counts by partition

| Label | Train/calibration | Held-out test |
|---|---:|---:|
| joy | 59 | 15 |
| sadness | 37 | 9 |
| anger | 33 | 3 |
| fear | 8 | 1 |
| disgust | 19 | 6 |
| surprise | 47 | 13 |
| neutral | 710 | 167 |

### Largest class confusions at selected tau

- Human **neutral** predicted as **surprise**: 21
- Human **joy** predicted as **neutral**: 11
- Human **surprise** predicted as **neutral**: 8
- Human **sadness** predicted as **neutral**: 6
- Human **neutral** predicted as **sadness**: 6

## Per-class results at selected tau

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.333 | 0.133 | 0.190 | 15 |
| sadness | 0.250 | 0.222 | 0.235 | 9 |
| anger | 0.000 | 0.000 | 0.000 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.148 | 0.308 | 0.200 | 13 |
| neutral | 0.793 | 0.778 | 0.785 | 167 |

## Caveats

- One human annotator; no inter-annotator agreement estimate.
- Only the last four available preceding messages and target are included; model tokenization may truncate long windows.
- Rare labels may have very small held-out support; interpret per-class scores and intervals cautiously.

The calibration curves and held-out confusion matrices are in this folder. `test_errors.jsonl` lists held-out mistakes, and `representative_examples.jsonl` includes correct and incorrect examples, by message ID. Message text is included only when the run uses `--include-text-examples`.
