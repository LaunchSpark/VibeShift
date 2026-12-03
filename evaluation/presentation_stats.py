"""Numbers for the per-teammate presentation, from files already in the repo.

    pixi run python -m evaluation.presentation_stats

Writes evaluation/results/presentation_w5/stats.json; dashboard/src/lib/presentation.test.ts
checks the deck against it. Inputs, all at W=5:
- human_labeled_dataset/: Braylon's and Trey's label files
- evaluation/results/combined_w5_20261126/: Isaiah's combined run (the deck's table and its Laya,
  the bot's checkpoint)
- evaluation/results/bot_laya_w5/: the bot's Laya on every labeled message (for agreement)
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
BOT_LAYA = RESULTS / "bot_laya_w5" / "predictions_bot_laya_w5.jsonl"
OUT = RESULTS / "presentation_w5" / "stats.json"
# The benchmark's laya is the base checkpoint, not the bot's; the bot's comes from BOT_LAYA.
BASELINES = ("distilroberta", "local_llm", "nrc_emolex")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    benchmark = {m["model"]: m for m in json.loads((BENCHMARK / "model_comparison.json").read_text())["models"]}
    laya = json.loads((COMBINED / "metrics.json").read_text())["results"]["pretrained_bot_laya"]["human_only"]
    laya_test = laya["test"]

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
    categories = Counter(
        categorize_error({"content": text[i]}, braylon[i], predicted[i]) for i in test_ids if predicted[i] != braylon[i]
    )

    bootstrap = laya_test["cluster_bootstrap_95"]
    stats = {
        "braylon_labels": {
            "n": len(braylon),
            "conversations": len({i.rsplit(":", 1)[0] for i in braylon}),
            "counts": {label: counts.get(label, 0) for label in LABELS},
        },
        "test": {"n": laya_test["n"], "counts": {k: v["support"] for k, v in laya_test["per_class"].items()}},
        "laya_macro_f1": {"value": laya_test["macro_f1"], **bootstrap["intervals"]["macro_f1"],
                          "unit": bootstrap["unit"], "groups": bootstrap["n_groups"]},
        "laya_errors": {"n": sum(categories.values()), "categories": dict(categories.most_common())},
        "latency_ms": {"laya": laya_test["mean_latency_ms"]}
        | {m: benchmark[m]["test"]["mean_latency_ms"] for m in BASELINES},
        "agreement": agreement,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
