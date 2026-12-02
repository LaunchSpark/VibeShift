# W=5 Model Comparison

All systems received the target message and up to four preceding messages. Whole conversations were held out by the same deterministic split. Each model's tau was selected on training/calibration data by neutral-rate matching, with balanced accuracy and Macro-F1 tie breaks.

Weighted F1 is the support-weighted average of per-class F1. Because neutral is about 78% of the held-out labels, it is strongly influenced by neutral performance. Macro-F1 gives each class equal weight; balanced accuracy averages class recall. Consider all three under this class imbalance.

Train/calibration: 913; held-out test: 214; test conversations: 10.

## Held-out test summary

| Model | Tau | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | Top-2 accuracy | Brier (↓) | Log loss (↓) | Kappa | Neutral human / predicted | Mean latency (ms) | Test cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| distilroberta | 0.7663 | 0.645 | 0.206 | 0.202 | 0.648 | 0.561 | 0.977 | 2.015 | 0.090 | 78.04% / 76.64% | 78.96 | $0.00000 |
| laya | 0.6579 | 0.645 | 0.367 | 0.302 | 0.670 | 0.893 | 0.658 | 1.247 | 0.216 | 78.04% / 67.76% | 1423.37 | $0.00000 |
| nrc_emolex | 0.6250 | 0.659 | 0.170 | 0.158 | 0.643 | 0.318 | 1.106 | 19.068 | 0.053 | 78.04% / 80.37% | 0.07 | $0.00000 |
| local_llm | 0.4581 | 0.650 | 0.177 | 0.178 | 0.650 | 0.262 | 1.014 | 2.867 | 0.083 | 78.04% / 78.04% | 1447.06 | $0.00000 |

## Majority-class reference

The majority-class baseline always predicts the most frequent training label (neutral). Its metrics on the same held-out rows:

| Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---:|---:|---:|---:|
| 0.780 | 0.143 | 0.125 | 0.684 |

## Training-only tau calibration

Tau is selected per model using training/calibration messages only. The selection criterion minimizes the absolute neutral-rate difference; ties prefer higher balanced accuracy, then Macro-F1, then lower tau.

| Model | Tau | Human neutral | Predicted neutral | Absolute gap (percentage points) |
|---|---:|---:|---:|---:|
| distilroberta | 0.766334 | 77.77% | 77.77% | 0.000 |
| laya | 0.657866 | 77.77% | 77.77% | 0.000 |
| nrc_emolex | 0.625000 | 77.77% | 76.89% | 0.876 |
| local_llm | 0.458126 | 77.77% | 77.77% | 0.000 |

## Exact model identities

| Runner | Model / resource | Revision or version | Device / notes |
|---|---|---|---|
| distilroberta | j-hartmann/emotion-english-distilroberta-base | 0e1cd914e3d46199ed785853e12b57304e04178b |  |
| laya | convaiinnovations/laya | 1c5edc17a7acd8701df6fc341c0d179f1c62c982 | target + up to four preceding |
| nrc_emolex | NRC EmoLex v0.92 | local resource | target + up to four preceding |
| local_llm | Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf67be50417f59c2c2f167def9a775 | cpu |

## Per-class and averaged held-out metrics

### distilroberta

Macro average: precision 0.218, recall 0.206, F1 0.202. Weighted average: precision 0.661, recall 0.645, F1 0.648.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.333 | 0.133 | 0.190 | 15 |
| sadness | 0.250 | 0.222 | 0.235 | 9 |
| anger | 0.000 | 0.000 | 0.000 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.148 | 0.308 | 0.200 | 13 |
| neutral | 0.793 | 0.778 | 0.785 | 167 |

Raw confusion matrix (rows=human, columns=predicted):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 2 | 0 | 1 | 0 | 0 | 1 | 11 |
| sadness | 0 | 2 | 0 | 1 | 0 | 0 | 6 |
| anger | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| disgust | 0 | 0 | 0 | 0 | 0 | 1 | 5 |
| surprise | 0 | 0 | 1 | 0 | 0 | 4 | 8 |
| neutral | 4 | 6 | 5 | 1 | 0 | 21 | 130 |

Row-normalized confusion matrix (each human-label row sums to 1 where supported):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 0.133 | 0.000 | 0.067 | 0.000 | 0.000 | 0.067 | 0.733 |
| sadness | 0.000 | 0.222 | 0.000 | 0.111 | 0.000 | 0.000 | 0.667 |
| anger | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| fear | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| disgust | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.833 |
| surprise | 0.000 | 0.000 | 0.077 | 0.000 | 0.000 | 0.308 | 0.615 |
| neutral | 0.024 | 0.036 | 0.030 | 0.006 | 0.000 | 0.126 | 0.778 |

Largest off-diagonal errors: neutral → surprise (21); joy → neutral (11); surprise → neutral (8); sadness → neutral (6); neutral → sadness (6).
Conversation-cluster bootstrap 95% intervals: `{"accuracy": {"high_95": 0.7811049793051549, "low_95": 0.5052284781721746}, "balanced_accuracy": {"high_95": 0.4641610593998365, "low_95": 0.15019389992839244}, "cohen_kappa": {"high_95": 0.2643327391398356, "low_95": -0.0034597299086786136}, "macro_f1": {"high_95": 0.25663002542676305, "low_95": 0.14539272895094427}, "weighted_f1": {"high_95": 0.7859399146652817, "low_95": 0.49448874133839593}}`.
Tau sweep: `tau_sweep_distilroberta.csv`.

### laya

Macro average: precision 0.337, recall 0.367, F1 0.302. Weighted average: precision 0.725, recall 0.645, F1 0.670.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.190 | 0.533 | 0.281 | 15 |
| sadness | 0.750 | 0.333 | 0.462 | 9 |
| anger | 0.143 | 0.667 | 0.235 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.444 | 0.308 | 0.364 | 13 |
| neutral | 0.834 | 0.725 | 0.776 | 167 |

Raw confusion matrix (rows=human, columns=predicted):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 8 | 0 | 1 | 0 | 0 | 0 | 6 |
| sadness | 0 | 3 | 1 | 0 | 0 | 0 | 5 |
| anger | 0 | 0 | 2 | 0 | 0 | 1 | 0 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| disgust | 1 | 0 | 1 | 0 | 0 | 1 | 3 |
| surprise | 0 | 0 | 0 | 0 | 0 | 4 | 9 |
| neutral | 33 | 1 | 9 | 0 | 0 | 3 | 121 |

Row-normalized confusion matrix (each human-label row sums to 1 where supported):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 0.533 | 0.000 | 0.067 | 0.000 | 0.000 | 0.000 | 0.400 |
| sadness | 0.000 | 0.333 | 0.111 | 0.000 | 0.000 | 0.000 | 0.556 |
| anger | 0.000 | 0.000 | 0.667 | 0.000 | 0.000 | 0.333 | 0.000 |
| fear | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| disgust | 0.167 | 0.000 | 0.167 | 0.000 | 0.000 | 0.167 | 0.500 |
| surprise | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.308 | 0.692 |
| neutral | 0.198 | 0.006 | 0.054 | 0.000 | 0.000 | 0.018 | 0.725 |

Largest off-diagonal errors: neutral → joy (33); surprise → neutral (9); neutral → anger (9); joy → neutral (6); sadness → neutral (5).
Conversation-cluster bootstrap 95% intervals: `{"accuracy": {"high_95": 0.7927256667426488, "low_95": 0.5282522343594837}, "balanced_accuracy": {"high_95": 0.4862296797469669, "low_95": 0.2863336265825345}, "cohen_kappa": {"high_95": 0.3853889325749326, "low_95": 0.09848123683767143}, "macro_f1": {"high_95": 0.3597619074488412, "low_95": 0.2125204390699369}, "weighted_f1": {"high_95": 0.8131685197449281, "low_95": 0.5489075601577608}}`.
Tau sweep: `tau_sweep_laya.csv`.

### nrc_emolex

Macro average: precision 0.158, recall 0.170, F1 0.158. Weighted average: precision 0.633, recall 0.659, F1 0.643.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.114 | 0.267 | 0.160 | 15 |
| sadness | 0.200 | 0.111 | 0.143 | 9 |
| anger | 0.000 | 0.000 | 0.000 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.000 | 0.000 | 0.000 | 13 |
| neutral | 0.791 | 0.814 | 0.802 | 167 |

Raw confusion matrix (rows=human, columns=predicted):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 4 | 1 | 0 | 0 | 0 | 0 | 10 |
| sadness | 1 | 1 | 0 | 1 | 0 | 0 | 6 |
| anger | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| disgust | 1 | 0 | 0 | 0 | 0 | 0 | 5 |
| surprise | 0 | 1 | 0 | 1 | 0 | 0 | 11 |
| neutral | 29 | 2 | 0 | 0 | 0 | 0 | 136 |

Row-normalized confusion matrix (each human-label row sums to 1 where supported):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 0.267 | 0.067 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 |
| sadness | 0.111 | 0.111 | 0.000 | 0.111 | 0.000 | 0.000 | 0.667 |
| anger | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| fear | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| disgust | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.833 |
| surprise | 0.000 | 0.077 | 0.000 | 0.077 | 0.000 | 0.000 | 0.846 |
| neutral | 0.174 | 0.012 | 0.000 | 0.000 | 0.000 | 0.000 | 0.814 |

Largest off-diagonal errors: neutral → joy (29); surprise → neutral (11); joy → neutral (10); sadness → neutral (6); disgust → neutral (5).
Conversation-cluster bootstrap 95% intervals: `{"accuracy": {"high_95": 0.743248549596717, "low_95": 0.5957189052394788}, "balanced_accuracy": {"high_95": 0.28844111636612857, "low_95": 0.12832267441860465}, "cohen_kappa": {"high_95": 0.15861247140155563, "low_95": -0.08141253609016907}, "macro_f1": {"high_95": 0.1905467397893294, "low_95": 0.1150138296448561}, "weighted_f1": {"high_95": 0.7331354940811036, "low_95": 0.5426516638956435}}`.
Tau sweep: `tau_sweep_nrc_emolex.csv`.

### local_llm

Macro average: precision 0.179, recall 0.177, F1 0.178. Weighted average: precision 0.650, recall 0.650, F1 0.650.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| joy | 0.333 | 0.333 | 0.333 | 15 |
| sadness | 0.125 | 0.111 | 0.118 | 9 |
| anger | 0.000 | 0.000 | 0.000 | 3 |
| fear | 0.000 | 0.000 | 0.000 | 1 |
| disgust | 0.000 | 0.000 | 0.000 | 6 |
| surprise | 0.000 | 0.000 | 0.000 | 13 |
| neutral | 0.796 | 0.796 | 0.796 | 167 |

Raw confusion matrix (rows=human, columns=predicted):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 5 | 0 | 0 | 0 | 1 | 0 | 9 |
| sadness | 1 | 1 | 0 | 0 | 1 | 0 | 6 |
| anger | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| disgust | 0 | 0 | 2 | 0 | 0 | 0 | 4 |
| surprise | 0 | 0 | 0 | 1 | 1 | 0 | 11 |
| neutral | 9 | 7 | 9 | 4 | 1 | 4 | 133 |

Row-normalized confusion matrix (each human-label row sums to 1 where supported):

| Human \ Predicted | joy | sadness | anger | fear | disgust | surprise | neutral |
|---|---:|---:|---:|---:|---:|---:|---:|
| joy | 0.333 | 0.000 | 0.000 | 0.000 | 0.067 | 0.000 | 0.600 |
| sadness | 0.111 | 0.111 | 0.000 | 0.000 | 0.111 | 0.000 | 0.667 |
| anger | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| fear | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| disgust | 0.000 | 0.000 | 0.333 | 0.000 | 0.000 | 0.000 | 0.667 |
| surprise | 0.000 | 0.000 | 0.000 | 0.077 | 0.077 | 0.000 | 0.846 |
| neutral | 0.054 | 0.042 | 0.054 | 0.024 | 0.006 | 0.024 | 0.796 |

Largest off-diagonal errors: surprise → neutral (11); neutral → joy (9); neutral → anger (9); joy → neutral (9); neutral → sadness (7).
Conversation-cluster bootstrap 95% intervals: `{"accuracy": {"high_95": 0.7287485623921793, "low_95": 0.552027620447376}, "balanced_accuracy": {"high_95": 0.29928662227602904, "low_95": 0.15319361569361573}, "cohen_kappa": {"high_95": 0.1969220378221312, "low_95": 0.008967566595814186}, "macro_f1": {"high_95": 0.20748692813598246, "low_95": 0.14816487350542515}, "weighted_f1": {"high_95": 0.749887562438383, "low_95": 0.5226077523245946}}`.
Tau sweep: `tau_sweep_local_llm.csv`.

## Highest held-out Macro-F1

Among completed models, **laya** has the highest Macro-F1 (0.302); accuracy 0.645, balanced accuracy 0.367. This is a ranking on a small single-annotator holdout, not proof of general superiority.

## Method and limitations

Gold labels are from one annotator, so these metrics measure agreement with that annotator rather than consensus truth. There are only 214 test messages from 10 conversations and only one fear example and three anger examples; rare-class metrics and confidence intervals are unstable. W=5 windows overlap; conversation-level splitting prevents overlapping context from crossing the train/test boundary. Models receive serialized context with the target marked; tokenizer truncation may discard older context for transformer models.

The NRC baseline counts dictionary word/emotion matches and has no learned language understanding. When a window has no recognized emotion words, it emits a hard neutral-only distribution; its zero probabilities for other classes produce the large held-out log loss (19.068). Laya, the zero-shot LLM, and transformer probabilities may not be calibrated on Discord. The local language model reports relative next-token scores; these are not guaranteed to be calibrated probabilities. EmoLex remains local and is not included in repository outputs.

## Artifacts

- `model_comparison.json`: complete numeric metrics and metadata.
- `predictions_*_w5.jsonl`: probabilities and run metadata per message.
- `tau_sweep_*.csv`: calibration scores across tau values.
- `confusion_*_raw.csv`, `confusion_*_normalized.csv`, `classification_*.csv`: per-model held-out matrices and class reports.
