---
name: comparing-agreement
description: Use when asked how much VibeShift's labelers or annotators agree, for inter-annotator agreement, inter-rater reliability, Cohen's or Fleiss' kappa, whether a model is as good as humans or the team, or to update the presentation's agreement slide (AGREEMENT).
---

# Comparing Agreement

`evaluation/annotation/agreement.py` compares people with each other, and models with people, on the same messages. Run it instead of writing new kappa code.

## Run it

From the repo root:

```bash
pixi run eval-agreement --window 5 --json
```

| Need | Add |
|---|---|
| Text instead of JSON | leave out `--json` |
| Labels stored elsewhere | `--labels PATH...` (files or folders) |
| Specific models | `--predictions FILE...` |
| Neutral cutoff | `--tau T` (applies to every model in that run, so run models with different cutoffs separately) |
| Only certain messages | `--ids FILE` (one message ID per line) |

`--help` lists the default folders. Label files are often gitignored, so ask each labeler for theirs. `pixi run` may rewrite `pixi.lock`; leave that out of your commit.

## Read the result

- `human.mean_kappa`: the team's agreement (mean Cohen's kappa across pairs).
- `models[].difference`: the model's mean kappa with the labelers, minus the labelers' mean kappa with each other on the same messages. Above 0 means the model agrees with people more than they agree with each other.
- `null`: kappa is undefined because only one label was used. It isn't 0 or 1.
- `skipped_models`: no messages in common, often because the predictions are for the sample data.

Report the kappa, number of messages (`n`), number of labelers, window size and tau together. With few messages, a small difference doesn't show that either side is better. Prediction files don't record their window size, so confirm it matches `--window`.

## If it says "need labels from at least 2 labelers"

Agreement can't be measured yet. Say so. `consensus_w*.jsonl` can't replace the label files: the committed ones come from one labeler (`n_labelers` is 1).

## Update the presentation

The deck's agreement slide uses the messages both labelers share, and each model's top label (tau 0). `evaluation/presentation_stats.py` runs this comparison with the bot's Laya and writes `evaluation/results/presentation_w5/stats.json`.

1. After label files change, rerun `pixi run python -m evaluation.presentation_stats`.
2. Copy the new numbers into `AGREEMENT` in `dashboard/src/lib/presentation.ts`.
3. Check the slide's wording in `dashboard/src/pages/presentation.tsx` still matches the result, even if Laya does worse.
4. Run `pixi run dash-test`; it checks the deck against `stats.json`.

For agreement on only the model table's 214 test messages, pass `--ids` with the `test` IDs from `evaluation/results/human_labeled_w5/split.jsonl` (the combined run uses the same split).
