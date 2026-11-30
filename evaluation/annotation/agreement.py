"""Compare how well people agree with each other and with the models.

Human vs human: percent agreement and Cohen's κ for each pair of labelers, their
mean, and Fleiss' κ, on the messages every labeler labeled. Model vs human: the
model's mean Cohen's κ with each labeler, next to the labelers' own mean κ on
those same messages, so the two numbers are comparable.

    pixi run eval-agreement --window 5
    pixi run eval-agreement --window 5 --json
    pixi run eval-agreement --window 5 --predictions evaluation/predictions/laya.jsonl --tau 0.66
    pixi run eval-agreement --window 5 --ids test_ids.txt

Reads per-labeler files, never consensus files: a consensus has already merged
the labelers, so it can't show how much they agreed.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from evaluation.common import io
from evaluation.common.labels import LABELS
from evaluation.eval.metrics import gated_label

from .reliability import fleiss_kappa, pairwise_cohen

Labels = dict[str, str]  # message id -> label

# `pixi run label-export` writes to the first; the dashboard's CSV labeling writes to the second.
DEFAULT_LABELS = (io.LABEL_FILES, io.ROOT.parent / "data" / "annotations" / "labels")


def load_labels(paths: list[Path], window: int) -> dict[str, Labels]:
    """labeler -> labels at one window size, from files or directories of ``*_w{window}.jsonl``.

    Uses each row's ``labeler``, not the filename: the dashboard puts the dataset in
    the filename, which would split one person into several labelers.
    """
    out: dict[str, Labels] = {}
    for path in paths:
        for file in sorted(path.glob(f"*_w{window}.jsonl")) if path.is_dir() else [path]:
            for row in io.read_jsonl(file):
                labeler = row.get("labeler") or file.stem.removesuffix(f"_w{window}")
                mid, label = row["id"], row["label"]
                size = row.get("window_size", window)
                if size != window:
                    raise SystemExit(f"{file}: {mid} was labeled at window size {size}, not {window}.")
                if label not in LABELS:
                    raise SystemExit(f"{file}: {mid} has unknown label {label!r}.")
                if out.setdefault(labeler, {}).setdefault(mid, label) != label:
                    raise SystemExit(f"{file}: {labeler} gave {mid} two different labels.")
    return out


def load_predictions(path: Path, tau: float) -> Labels:
    """Predicted labels, with the evaluation's neutral cutoff τ applied (0 = top label)."""
    out = {}
    for row in io.read_jsonl(path):
        io.validate_prediction_row(row)
        out[row["id"]] = gated_label(row["probs"], row["raw_top_label"], tau)
    return out


def _kappa(a: Labels, b: Labels, ids: list[str]) -> float | None:
    """Cohen's κ on ``ids``, or None when undefined (both used only one, identical label)."""
    if len({labels[i] for labels in (a, b) for i in ids}) < 2:
        return None
    (value,) = pairwise_cohen({"a": {i: a[i] for i in ids}, "b": {i: b[i] for i in ids}}).values()
    return None if math.isnan(value) else float(value)


def _mean(values: list[float | None]) -> float | None:
    """Mean, or None if any value is undefined: skipping one would change what's being compared."""
    return None if not values or None in values else sum(values) / len(values)


def _human(by_labeler: dict[str, Labels], ids: list[str]) -> dict:
    pairs = [
        {
            "a": a,
            "b": b,
            "kappa": _kappa(by_labeler[a], by_labeler[b], ids),
            "percent": 100 * sum(by_labeler[a][i] == by_labeler[b][i] for i in ids) / len(ids),
        }
        for a, b in combinations(sorted(by_labeler), 2)
    ]
    table = [[sum(labels[i] == k for labels in by_labeler.values()) for k in LABELS] for i in ids]
    one_label = sum(any(col) for col in zip(*table)) < 2
    return {
        "n": len(ids),
        "pairs": pairs,
        "mean_kappa": _mean([p["kappa"] for p in pairs]),
        "fleiss_kappa": None if one_label else fleiss_kappa(table),
    }


def compare(
    by_labeler: dict[str, Labels], predictions: dict[str, Labels], ids: set[str] | None = None
) -> dict:
    """Agreement on the messages every labeler labeled, optionally limited to ``ids``."""
    if len(by_labeler) < 2:
        raise SystemExit(f"need labels from at least 2 labelers (found {sorted(by_labeler) or 'none'}).")
    shared = set.intersection(*(set(labels) for labels in by_labeler.values()))
    if ids is not None:
        shared &= ids
    if not shared:
        raise SystemExit("no message" + (" in --ids" if ids is not None else "") + " has been labeled by every labeler.")

    models, skipped = [], []
    for name, predicted in sorted(predictions.items()):
        common = sorted(shared & predicted.keys())
        if not common:
            skipped.append(name)
            continue
        per_labeler = {who: _kappa(labels, predicted, common) for who, labels in sorted(by_labeler.items())}
        model_mean = _mean(list(per_labeler.values()))
        human_mean = _human(by_labeler, common)["mean_kappa"]
        models.append({
            "model": name,
            "n": len(common),
            "kappa_by_labeler": per_labeler,
            "mean_kappa": model_mean,
            "human_mean_kappa": human_mean,
            "difference": None if model_mean is None or human_mean is None else model_mean - human_mean,
        })
    return {
        "labelers": {who: len(labels) for who, labels in sorted(by_labeler.items())},
        "requested_ids": None if ids is None else len(ids),
        "human": _human(by_labeler, sorted(shared)),
        "models": models,
        "skipped_models": skipped,
    }


def _fmt(value: float | None, sign: str = "") -> str:
    return "undefined" if value is None else f"{value:{sign}.3f}"


def print_report(result: dict) -> None:
    human = result["human"]
    print(f"window size {result['window']}, τ = {result['tau']}")
    print("labelers: " + ", ".join(f"{who} ({n} labels)" for who, n in result["labelers"].items()))
    if result["requested_ids"] is not None:
        print(f"--ids: {human['n']} of {result['requested_ids']} messages labeled by everyone")
    print(f"\nHuman vs human ({human['n']} messages everyone labeled)")
    for p in human["pairs"]:
        print(f"  {p['a']} vs {p['b']}: κ {_fmt(p['kappa'])}, {p['percent']:.1f}% agreement")
    print(f"  mean Cohen's κ: {_fmt(human['mean_kappa'])}")
    print(f"  Fleiss' κ: {_fmt(human['fleiss_kappa'])}")
    print("\nModel vs human (mean Cohen's κ; both columns use the same messages)")
    for m in result["models"]:
        print(f"  {m['model']}: model {_fmt(m['mean_kappa'])}, humans {_fmt(m['human_mean_kappa'])}, "
              f"difference {_fmt(m['difference'], '+')} ({m['n']} of {human['n']} messages)")
    if not result["models"]:
        print("  no predictions for these messages")
    if result["skipped_models"]:
        print("  skipped (no messages in common): " + ", ".join(result["skipped_models"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, required=True, help="window size the labels were made at")
    ap.add_argument("--labels", type=Path, nargs="+", metavar="PATH",
                    help="label files or directories (default: " + " and ".join(
                        str(p.relative_to(io.ROOT.parent) if p.is_relative_to(io.ROOT.parent) else p)
                        for p in DEFAULT_LABELS) + ")")
    ap.add_argument("--predictions", type=Path, nargs="+", metavar="FILE",
                    help="prediction files made at the same window size "
                         "(default: every file in evaluation/predictions)")
    ap.add_argument("--tau", type=float, default=0.0,
                    help="neutral cutoff for every prediction file (default 0: use the top label)")
    ap.add_argument("--ids", type=Path, metavar="FILE",
                    help="only compare these message ids, one per line (for example, a held-out test set)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args()

    for path in [*(args.labels or []), *(args.predictions or []), *([args.ids] if args.ids else [])]:
        if not path.exists():
            raise SystemExit(f"{path} not found.")
    files = args.predictions or sorted(io.PREDICTIONS.glob("*.jsonl"))
    if len({f.stem for f in files}) < len(files):
        raise SystemExit("prediction files need different names: the filename is the model's name.")
    ids = {line.strip() for line in args.ids.read_text().splitlines() if line.strip()} if args.ids else None

    searched = args.labels or DEFAULT_LABELS
    by_labeler = load_labels([p for p in searched if p.exists()], args.window)
    if len(by_labeler) < 2:
        raise SystemExit(
            f"need labels from at least 2 labelers at window size {args.window} "
            f"(found {sorted(by_labeler) or 'none'} in {', '.join(map(str, searched))})."
        )
    result = compare(by_labeler, {f.stem: load_predictions(f, args.tau) for f in files}, ids)
    result = {"window": args.window, "tau": args.tau, **result}
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
