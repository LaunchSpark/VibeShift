# VibeShift — Project Overview and Current Status

> Discord-ready project summary, based on the repository and the completed W=5 evaluation. Checkboxes describe evidence in this checkout; they do not imply that every open GitHub issue is finished.

## In one paragraph

VibeShift is a college artificial intelligence project that collects Discord text messages, assigns one of seven emotion categories to each message, stores the results, and displays aggregate trends in a dashboard. It is intended to help explore emotional tone in a community over time. It classifies text, not a person's actual internal feelings. The current repository contains a working bot/dashboard code path and substantial evaluation tooling. The supplied W=5 labels have now been evaluated against four systems—DistilRoBERTa, the requested Laya checkpoint, NRC EmoLex, and a local zero-shot Qwen language model—with all systems receiving the target and up to four prior messages. The broader project is not yet fully submission-ready: W=5 labels come from one annotator, rare classes have very little test support, system validation remains incomplete, and some teammate branches are not integrated.

## What the project attempts to achieve

1. Collect accessible Discord text messages and preserve enough metadata/context to analyze them.
2. Classify messages into **joy, sadness, anger, fear, disgust, surprise,** or **neutral**.
3. Store scores and show aggregate trends by time, channel, and member in a dashboard.
4. Compare automated classifiers with human judgments and explain where they disagree.
5. Use a confidence threshold, called **tau (τ)**, to decide when a message should be called neutral instead of one of the six non-neutral emotions.

## What is done

- [x] The repository has a Discord bot, persistence layer, emotion scoring path, daily rollups, and dashboard. The README documents message collection and dashboard behavior.
- [x] The seven-category schema and labeling/import/export/consensus/reliability tooling exist in the evaluation code.
- [x] Predictions were generated for all **1,127** supplied human-labeled message IDs for four systems. All use the same W=5 input and are aligned by message ID; model revisions and runtime metadata are recorded.
- [x] The W=5 dataset was audited, a deterministic conversation-grouped 80/20 split was made, tau was calibrated independently per model using only training/calibration data, and held-out results, class reports, confusion matrices, sweeps, intervals, and machine-readable outputs were generated.
- [x] The W=5 evaluation and comparison implementation has validation, metrics, context-window, and synthetic end-to-end tests (**11 passed** in the focused run).
- [x] Non-model repository tests outside Teammate D's stacking module passed: **137 passed, 4 deselected**. A separate Teammate D stacking test crashed inside native SciPy/Windows runtime code; see “What remains.”
- [x] DistilRoBERTa revision: `0e1cd914e3d46199ed785853e12b57304e04178b`; Laya revision: `1c5edc17a7acd8701df6fc341c0d179f1c62c982`; local Qwen revision: `7ae557604adf67be50417f59c2c2f167def9a775`.

## W=5 evaluation result at a glance

- **Human labels:** 1,127 messages from 51 conversations; one annotator; 877 labels (77.8%) are neutral.
- **Split:** 913 train/calibration messages from 41 conversations and 214 held-out test messages from 10 conversations. Whole conversations remain in one partition.
- **Human/model context:** each system received the target plus up to four preceding messages, matching the annotation window. Transformer models can truncate long windows at their input limit.
- **Held-out comparison:**

  | Model | Accuracy | Macro-F1 | Weighted F1 |
  |---|---:|---:|---:|
  | Laya | 0.645 | **0.302** | **0.670** |
  | DistilRoBERTa | 0.645 | 0.202 | 0.648 |
  | Local zero-shot Qwen | 0.650 | 0.178 | 0.650 |
  | NRC EmoLex | 0.659 | 0.158 | 0.643 |
  | Always-neutral baseline | **0.780** | 0.125 | 0.684 |

- **How to read the F1 scores:** weighted F1 is the support-weighted average of per-class F1, so common classes contribute more. Because neutral is about 78% of this test set, weighted F1 is strongly influenced by neutral performance. Macro-F1 gives every class equal weight; balanced accuracy averages class recall. The weighted score is useful for expected performance on this class mix, while Macro-F1 and balanced accuracy expose rare-class weakness.
- **Interpretation:** Among the four model systems, Laya has the best weighted and macro F1. The neutral-only baseline still has higher weighted F1 (0.684) and accuracy (0.780). Laya's advantage is in treating minority classes better; confidence intervals overlap, so the ranking is uncertain on this 10-conversation test set.
- **Calibration:** each model's tau was selected on training data to match the human neutral rate (77.77%). On test, human neutral was 78.04%; Laya predicted 67.76%, DistilRoBERTa 76.64%, NRC 80.37%, and Qwen 78.04%.
- **Uncertainty:** the 214 test messages come from only 10 conversations. Test support for anger is 3 and fear is 1, so rare-class estimates are especially unstable. One annotator means no inter-annotator agreement can be measured.

Full metrics for every model: [`evaluation/results/human_labeled_w5/model_comparison_report.md`](evaluation/results/human_labeled_w5/model_comparison_report.md). DistilRoBERTa-specific report: [`evaluation/results/human_labeled_w5/evaluation_report.md`](evaluation/results/human_labeled_w5/evaluation_report.md). Method, assumptions, commands, and limitations: [`evaluation/HUMAN_W5_EXPERIMENT.md`](evaluation/HUMAN_W5_EXPERIMENT.md).

## Teammate responsibilities and status

The proposal groups some work across people, and repository issues do not define every boundary cleanly. The responsibilities below summarize the available branch names, issue descriptions, proposal, and checked-in code; they are not a substitute for the team assigning ownership.

### Teammate A — data and human annotation

- [x] Shared labeling workflow, seven-label schema, queues/import/export, consensus, and reliability tools exist.
- [x] The supplied W=5 label file was validated and used for the evaluation in this repository.
- [ ] The supplied W=5 labels have only one annotator; they do not establish consensus or annotator reliability.
- [ ] Ownership of final curation, annotation coordination, and reliability analysis is still not clearly separated from Teammate B's work.

### Teammate B — statistics and tau analysis

- [x] The fetched B branch contains threshold sweep/selection and statistical-analysis work, including bootstrap-based uncertainty and error analysis.
- [x] This W=5 experiment independently calibrated tau on its training partition and reports held-out metrics and conversation-cluster bootstrap intervals.
- [ ] B's fetched branch is not merged into the current Teammate D branch; the team has not documented a final integrated benchmark run from B's work.

### Teammate C — comparison models

- [x] The fetched C branch contains runners for comparison classifiers, including DistilRoBERTa, a GoEmotions model, and a zero-shot language-model option.
- [x] DistilRoBERTa and a local zero-shot LLM were run on W=5 with predictions, timing, and held-out metrics.
- [ ] C's branch is not merged here, and its entire planned baseline set has not been run and reported on this W=5 split.

### Teammate D — NRC lexicon, stacking, and final reporting

- [x] The current branch contains NRC lexicon scoring, context features, stacking code, and evaluation/reporting work.
- [x] The W=5 comparison report includes NRC EmoLex results using the locally supplied, licensed lexicon archive; the lexicon itself stays ignored and local.
- [ ] A Teammate D stacking test crashed in native SciPy/Windows runtime code. The stacker result is not verified by a successful test run, and no final stacked-model score is established by this W=5 report.

## What remains before calling the whole project complete

- [ ] Decide as a team whether the single-annotator W=5 experiment is sufficient for the course deliverable; it cannot support inter-annotator agreement or consensus claims.
- [x] All four compared systems received the same W=5 context; context serialization and model limits are documented.
- [x] The requested `convaiinnovations/laya` checkpoint was evaluated and its exact revision was recorded.
- [x] DistilRoBERTa, Laya, NRC EmoLex, and local Qwen were compared on one frozen split. Additional C baselines and the stacked model remain to be run if required by the course.
- [ ] Generate and verify actual NRC/stacking predictions with the stacker; this comparison includes the NRC baseline but not the stacker.
- [ ] Complete and evidence the original proposal's system validation, including capture completeness, recovery, and latency, where those are part of the submission rubric.
- [ ] Update stale evaluation/design documentation and agree on final deliverables. The current repository includes older 300-message/75-dev/225-test wording alongside newer labeling work.
- [ ] Review and merge B/C work if the team wants those branches in the shared project. They are fetched remote refs, not part of the current branch.
- [ ] Review all output and data licensing/privacy expectations before distributing message excerpts. Example files can include text only when explicitly generated with `--include-text-examples`.

## Repository and issue status

- Current branch: `codex/teammate-d-nrc-stacking-report`, at `7a38ff7` (`Implement Teammate D evaluation work`). The current branch tracks its remote. `main` is at `d7e9d67`.
- Remote branches `origin/feat/teammate-b-tau-analysis` and `origin/feat/teammate-c-baselines` are present but unmerged here.
- The W=5 experiment is the evaluation completed for this request. **The separate GitHub issue describing a W=1/W=4 consensus benchmark was not implemented or edited.** Do not treat the W=5 run as completion of that issue.
- Other open issue areas include production tau configuration/dashboard integration, annotation/reliability/finalization, system validation, baseline model runs, and NRC/stacking results. Existing code may cover part of an issue, but a code file alone is not evidence that its acceptance criteria or end-to-end results are complete.
- No GitHub issues were closed or edited, and no commits or pushes were made.

## Vague or confusing terms/tasks

- **“Mood” or “emotion trends”** can sound like the system knows how a person feels. It only aggregates labels predicted from message text; describe the dashboard as text-based emotion estimates.
- **“Reasonable tau”** has no unique numeric answer. For this run it was made concrete: minimize the training-set neutral-rate gap, then break ties using balanced accuracy, Macro-F1, and lower tau. Another objective could select another threshold.
- **“W=5 labels”** describes what context the human annotator saw. It does not mean the model saw five messages; this run's model input was the target message only.
- **“Final benchmark”** is ambiguous because the repository has both the supplied W=5 labels used here and a separate W=1/W=4 consensus plan. This report documents only the former and leaves the latter issue untouched.
- **“Complete all outstanding requirements”** is broader than a single model run: it spans data/labeling, comparisons, deployment/dashboard, reliability, and system tests. Open issues need explicit acceptance evidence and owner sign-off; this evaluation does not claim all project requirements are done.
- **“System validation”** needs measurable checks to be actionable: for example, messages captured versus expected, behavior after downtime/recovery, and end-to-end scoring latency. The proposal names these concerns but the repository does not yet provide a complete final validation report.
- **“Context-dependent” and “sarcasm” flags** need annotation instructions and examples so multiple reviewers would apply them consistently. They are reviewer metadata, not additional model output categories.
- **“Stacking”** means a trained combiner learns from base-model scores/features. It requires leakage-safe base predictions and a successful end-to-end train/test run; having the stacking script present is not the same as having validated stacked results.

## Test and reproduction notes

W=5 tests are in `tests/test_human_labeled_w5.py` and `tests/test_w5_model_comparison.py`; the focused run completed with **11 passed**. The wider non-model suite excluding `tests/test_teammate_d.py` previously completed with **137 passed, 4 deselected**. The Teammate D stacking test hit a fatal native SciPy exception and should be rerun in a compatible environment before claiming it works. The older model test tied to the unavailable historical Laya checkpoint was not run; the user-selected Laya checkpoint and the other W=5 models were evaluated separately.

From the repository root, the intended Pixi commands are:

```powershell
pixi run eval-human-w5 --mode audit
pixi run eval-human-w5 --mode predict
pixi run eval-human-w5 --mode evaluate --include-text-examples
```

The environment used for this run had a `pixi run` startup limitation, so verification used the project's installed Python/pytest environment directly. The exact model commit, dataset fingerprints, split, and predictions are recorded in `evaluation/results/human_labeled_w5/`.

## Terms and acronyms

- **AI** — artificial intelligence.
- **API** — application programming interface; here, a service interface used by an external model.
- **Baseline** — a simple reference system used to judge whether a more complex model adds value.
- **Balanced accuracy** — average recall across classes, so common classes do not dominate the score.
- **Brier score** — probability error score; lower is better.
- **CI** — confidence interval, a range expressing uncertainty in an estimate.
- **Conversation-cluster bootstrap** — repeatedly resampling whole conversations to estimate uncertainty while accounting for messages from the same conversation being related.
- **Cohen's kappa** — agreement between two sets of labels adjusted for agreement expected by chance.
- **CSV** — comma-separated values, a table file format.
- **Dev / development or calibration set** — examples used to choose model settings such as tau.
- **DistilRoBERTa** — a smaller/faster version of the RoBERTa language-model architecture; here, the requested pretrained emotion classifier.
- **F1** — a score combining precision and recall. **Macro-F1** averages each class equally. **Weighted F1** averages class F1 values using each class's share of the examples, so a common class such as neutral has more influence.
- **GoEmotions** — an emotion-labeled Reddit comment dataset used in prior model work; its score is not a Discord benchmark score.
- **JSONL** — JSON Lines; one JSON object per line.
- **LLM** — large language model.
- **NLP** — natural language processing, computational analysis of language.
- **NRC / EmoLex** — the National Research Council of Canada Emotion Lexicon, a word-to-emotion resource.
- **PocketBase** — the database/server component used by this project.
- **Tau (τ)** — confidence cutoff. Under this project's gate, a message becomes neutral when its strongest non-neutral probability is below tau.
- **Top-2 accuracy** — fraction of examples where the correct class is among the model's two highest-probability classes.
- **W=5** — a five-message annotation window: the target plus up to four preceding messages.
- **Zero-shot** — classification without training on this project's labeled examples.
