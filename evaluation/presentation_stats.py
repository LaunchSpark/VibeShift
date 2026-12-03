"""Numbers for the per-teammate presentation, from files already in the repo.

    pixi run python -m evaluation.presentation_stats

Writes evaluation/results/presentation_w5/stats.json; dashboard/src/lib/presentation.test.ts
checks the deck against it. Inputs, all at W=5:
- human_labeled_dataset/: Braylon's and Trey's label files
- evaluation/results/combined_w5_20261126/: Isaiah's combined run (the deck's table and its Laya,
  the bot's checkpoint)
- evaluation/results/bot_laya_w5/: the bot's Laya on every labeled message (for agreement), and
  its τ sweep on the 913 training messages
- evaluation/results/human_labeled_w5/: Isaiah's benchmark (test split, other baselines, latency)
- data/discord_messages.csv: message text, only for Braylon's error categories
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from evaluation.annotation.agreement import compare, load_labels, load_predictions
from evaluation.common import io
from evaluation.common.labels import LABELS
from evaluation.eval.error_analysis import categorize_error
from evaluation.human_labeled_w5 import gate

ROOT = io.ROOT.parent
LABELED = ROOT / "human_labeled_dataset"
RESULTS = io.ROOT / "results"
BENCHMARK = RESULTS / "human_labeled_w5"
COMBINED = RESULTS / "combined_w5_20261126"
BOT_LAYA_RUN = RESULTS / "bot_laya_w5"
BOT_LAYA = BOT_LAYA_RUN / "predictions_bot_laya_w5.jsonl"
OUT = RESULTS / "presentation_w5" / "stats.json"
# The benchmark's laya is the base checkpoint, not the bot's; the bot's comes from BOT_LAYA.
BASELINES = ("distilroberta", "local_llm", "nrc_emolex")


def kind(text: str) -> str:
    """Braylon's error category from the text alone, so it applies to right answers too.

    Short replies are checked first, so slang messages have at least four words.
    """
    return categorize_error({"content": text}, "", "-")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tau_curve(step: float = 0.05) -> dict:
    """The bot's Laya on the training messages as τ rises, sampled every `step`.

    Between the thresholds in the sweep nothing changes, so each point takes the last sweep row at
    or below it.
    """
    with (BOT_LAYA_RUN / "tau_sweep_bot_laya.csv").open(encoding="utf-8") as f:
        sweep = sorted(({k: float(v) for k, v in row.items()} for row in csv.DictReader(f)), key=lambda r: r["tau"])
    run = json.loads((BOT_LAYA_RUN / "model_comparison.json").read_text())
    selected = run["models"][0]
    points = []
    for i in range(round(1 / step) + 1):
        tau = round(i * step, 6)
        row = [r for r in sweep if r["tau"] <= tau + 1e-12][-1]
        points.append({"tau": tau, "neutral_pct": row["predicted_neutral_pct"], "macro_f1": row["macro_f1"]})
    chosen = min(sweep, key=lambda r: abs(r["tau"] - selected["selected_tau"]))
    best = max(sweep, key=lambda r: (r["macro_f1"], -r["tau"]))
    return {
        "messages": run["split"]["train_n"],
        "human_neutral_pct": selected["calibration_human_neutral_pct"],
        "selected": {"tau": selected["selected_tau"], "neutral_pct": chosen["predicted_neutral_pct"],
                     "macro_f1": chosen["macro_f1"]},
        "best_macro_f1": {"tau": best["tau"], "neutral_pct": best["predicted_neutral_pct"], "macro_f1": best["macro_f1"]},
        "points": points,
    }


def main() -> None:
    benchmark = {m["model"]: m for m in json.loads((BENCHMARK / "model_comparison.json").read_text())["models"]}
    laya = json.loads((COMBINED / "metrics.json").read_text())["results"]["pretrained_bot_laya"]["human_only"]
    laya_test = laya["test"]
    bootstrap = laya_test["cluster_bootstrap_95"]

    labels = load_labels([LABELED], 5)
    braylon = labels["braylon-trail"]
    counts = Counter(braylon.values())

    # People vs each other and vs the models, on the messages both people labeled, using each
    # model's top label (τ = 0): agreement compares raw judgments.
    predictions = {"laya": load_predictions(BOT_LAYA, 0.0)}
    predictions |= {m: load_predictions(BENCHMARK / f"predictions_{m}_w5.jsonl", 0.0) for m in BASELINES}
    agreement = compare(labels, predictions)

    # Braylon's error categories for the bot's Laya on the table's 214 test messages, at the
    # table's τ. Both experiments split the same way; the check below fails if they don't.
    test_ids = [r["id"] for r in _read_jsonl(BENCHMARK / "split.jsonl") if r["split"] == "test"]
    probs = {r["id"]: r["probs"] for r in _read_jsonl(COMBINED / "predictions_pretrained_bot_laya.jsonl")}
    predicted = {i: gate(probs[i], laya["selected_tau"]) for i in test_ids}
    correct = sum(predicted[i] == braylon[i] for i in test_ids)
    if len(test_ids) != laya_test["n"] or abs(correct / len(test_ids) - laya_test["accuracy"]) > 1e-9:
        raise ValueError("the benchmark's test split doesn't reproduce the combined run's Laya result")
    text = {
        f"{r['conversation_key']}:{r['conversation_message_number']}": r["message"]
        for r in csv.DictReader((ROOT / "data" / "discord_messages.csv").open(encoding="utf-8-sig"))
    }
    categories = Counter(kind(text[i]) for i in test_ids if predicted[i] != braylon[i])

    # How many test messages fall in each category, right or wrong, to compare with the misses.
    test_kinds = Counter(kind(text[i]) for i in test_ids)

    stats = {
        "braylon_labels": {
            "n": len(braylon),
            "conversations": len({i.rsplit(":", 1)[0] for i in braylon}),
            "counts": {label: counts.get(label, 0) for label in LABELS},
        },
        "test": {"n": laya_test["n"], "counts": {k: v["support"] for k, v in laya_test["per_class"].items()}},
        "laya_macro_f1": {"value": laya_test["macro_f1"], **bootstrap["intervals"]["macro_f1"],
                          "unit": bootstrap["unit"], "groups": bootstrap["n_groups"]},
        "laya_errors": {"n": sum(categories.values()), "categories": dict(categories.most_common()),
                        "test_messages": dict(test_kinds.most_common())},
        "latency_ms": {"laya": laya_test["mean_latency_ms"]}
        | {m: benchmark[m]["test"]["mean_latency_ms"] for m in BASELINES},
        "agreement": agreement,
        "laya_tau": tau_curve(),
        "table_tau": laya["selected_tau"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
