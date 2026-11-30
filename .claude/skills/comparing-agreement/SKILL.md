---
name: comparing-agreement
description: Use when asked how much VibeShift's labelers or annotators agree, for inter-annotator agreement, inter-rater reliability, Cohen's or Fleiss' kappa, whether a model is as good as humans or the team, or to fill in the presentation's "Our team's agreement" TBD (TEAM_AGREEMENT).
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

Agreement can't be measured yet. Say so and leave the TBD in place. `consensus_w*.jsonl` can't replace the label files: the committed ones come from one labeler (`n_labelers` is 1).

## Fill in the slide's TBD

The slide's model scores use 214 held-out W=5 messages. The repo doesn't list their IDs (`split.json` has only counts), so get the list from whoever ran `evaluation/train_combined_w5.py`.

1. Run with `--window 5 --ids FILE`. Continue only if `requested_ids` and `human.n` are both 214.
2. Set `TEAM_AGREEMENT` in `dashboard/src/lib/presentation.ts` to `human.mean_kappa`.
3. In `dashboard/src/pages/presentation.tsx`, replace "Not measured yet" and the "We expect Laya to compare well..." sentence with what the result shows, even if Laya does worse. Compare Laya using `models[].difference` from its predictions at the tau used for the slide (`selected_tau` in `evaluation/results/combined_w5_20261126/metrics.json`). The table's kappa uses only one annotator's labels. Without Laya's predictions, report the team's number without saying how Laya compares.
4. Run `pixi run dash-test`.
