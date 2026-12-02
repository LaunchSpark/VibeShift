# W=5 Model Comparison

All systems received the target message and up to four preceding messages. Whole conversations were held out by the same deterministic split. Each model's tau was selected on training/calibration data by neutral-rate matching, with balanced accuracy and Macro-F1 tie breaks.

Weighted F1 is the support-weighted average of per-class F1. Because neutral is about 78% of the held-out labels, it is strongly influenced by neutral performance. Macro-F1 gives each class equal weight; balanced accuracy averages class recall. Consider all three under this class imbalance.

Train/calibration: 913; held-out test: 214; test conversations: 10.

## Held-out test summary

| Model | Tau | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | Top-2 accuracy | Brier (↓) | Log loss (↓) | Kappa | Neutral human / predicted | Mean latency (ms) | Test cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bot_laya | 0.7318 | 0.673 | 0.381 | 0.333 | 0.702 | 0.874 | 0.775 | 1.428 | 0.303 | 78.04% / 65.42% | 1476.24 | $0.00000 |

## Majority-class reference

The majority-class baseline always predicts the most frequent training label (neutral). Its metrics on the same held-out rows:

| Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---:|---:|---:|---:|
| 0.780 | 0.143 | 0.125 | 0.684 |

## Training-only tau calibration

Tau is selected per model using training/calibration messages only. The selection criterion minimizes the absolute neutral-rate difference; ties prefer higher balanced accuracy, then Macro-F1, then lower tau.

| Model | Tau | Human neutral | Predicted neutral | Absolute gap (percentage points) |
|---|---:|---:|---:|---:|
| bot_laya | 0.731800 | 77.77% | 77.77% | 0.000 |

## Exact model identities

| Runner | Model / resource | Revision or version | Device / notes |
|---|---|---|---|
| bot_laya | LaunchSpark/laya-emotion-tracker@e7fdadbb5de7efe2ac9dad4511509df14a793554+w5-context-v1 | e7fdadbb5de7efe2ac9dad4511509df14a793554 | target + up to four preceding |

## Per-class and averaged held-out metrics

### bot_laya

Macro average: precision 0.368, recall 0.381, F1 0.333. Weighted average: precision 0.768, recall 0.673, F1 0.702.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.229 | 0.733 | 0.349 | 15 |
| sadness | 0.750 | 0.333 | 0.462 | 9 |
| anger | 0.091 | 0.333 | 0.143 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.636 | 0.538 | 0.583 | 13 |
| neutral | 0.871 | 0.731 | 0.795 | 167 |

Raw confusion matrix (rows=human, columns=predicted):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 11 | 0 | 1 | 0 | 0 | 0 | 3 |
| sadness | 0 | 3 | 1 | 0 | 0 | 0 | 5 |
| anger | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| disgust | 1 | 0 | 1 | 0 | 0 | 1 | 3 |
| surprise | 1 | 0 | 0 | 0 | 0 | 7 | 5 |
| neutral | 35 | 1 | 7 | 0 | 0 | 2 | 122 |

Row-normalized confusion matrix (each human-label row sums to 1 where supported):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 0.733 | 0.000 | 0.067 | 0.000 | 0.000 | 0.000 | 0.200 |
| sadness | 0.000 | 0.333 | 0.111 | 0.000 | 0.000 | 0.000 | 0.556 |
| anger | 0.000 | 0.000 | 0.333 | 0.000 | 0.000 | 0.333 | 0.333 |
| fear | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| disgust | 0.167 | 0.000 | 0.167 | 0.000 | 0.000 | 0.167 | 0.500 |
| surprise | 0.077 | 0.000 | 0.000 | 0.000 | 0.000 | 0.538 | 0.385 |
| neutral | 0.210 | 0.006 | 0.042 | 0.000 | 0.000 | 0.012 | 0.731 |

Largest off-diagonal errors: neutral → joy (35); neutral → anger (7); surprise → neutral (5); sadness → neutral (5); joy → neutral (3).
Conversation-cluster bootstrap 95% intervals: `{"accuracy": {"high_95": 0.8137770897832817, "low_95": 0.5713812677388836}, "balanced_accuracy": {"high_95": 0.587830666911422, "low_95": 0.30762816605715837}, "cohen_kappa": {"high_95": 0.4749176483893194, "low_95": 0.17053715406271536}, "macro_f1": {"high_95": 0.38468738622536913, "low_95": 0.2749511996916994}, "weighted_f1": {"high_95": 0.8333957009599109, "low_95": 0.600490143740317}}`.
Tau sweep: `tau_sweep_bot_laya.csv`.

## Highest held-out Macro-F1

Among completed models, **bot_laya** has the highest Macro-F1 (0.333); accuracy 0.673, balanced accuracy 0.381. This is a ranking on a small single-annotator holdout, not proof of general superiority.

## Method and limitations

Gold labels are from one annotator, so these metrics measure agreement with that annotator rather than consensus truth. There are only 214 test messages from 10 conversations and only one fear example and three anger examples; rare-class metrics and confidence intervals are unstable. W=5 windows overlap; conversation-level splitting prevents overlapping context from crossing the train/test boundary. Models receive serialized context with the target marked; tokenizer truncation may discard older context for transformer models.

The NRC baseline counts dictionary word/emotion matches and has no learned language understanding. When a window has no recognized emotion words, it emits a hard neutral-only distribution; its zero probabilities for other classes produce the large held-out log loss (19.068). Laya, the zero-shot LLM, and transformer probabilities may not be calibrated on Discord. The local language model reports relative next-token scores; these are not guaranteed to be calibrated probabilities. EmoLex remains local and is not included in repository outputs.

## Artifacts

- `model_comparison.json`: complete numeric metrics and metadata.
- `predictions_*_w5.jsonl`: probabilities and run metadata per message.
- `tau_sweep_*.csv`: calibration scores across tau values.
- `confusion_*_raw.csv`, `confusion_*_normalized.csv`, `classification_*.csv`: per-model held-out matrices and class reports.
