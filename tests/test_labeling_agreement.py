import json
import sys

import pytest

from evaluation.annotation import agreement
from evaluation.common import io
from evaluation.common.labels import LABELS

A = {"c:1": "joy", "c:2": "anger", "c:3": "joy", "c:4": "anger"}
B = {"c:1": "joy", "c:2": "anger", "c:3": "joy", "c:4": "joy"}


def _labels(path, labeler, labels, window=5):
    io.write_jsonl(path, [
        {"id": i, "labeler": labeler, "window_size": window, "label": label} for i, label in labels.items()
    ])


def _prediction(mid, label, p=1.0):
    rest = (1 - p) / (len(LABELS) - 1)
    return {"id": mid, "model": "m", "probs": {k: p if k == label else rest for k in LABELS},
            "raw_top_label": label, "latency_ms": 1.0}


def test_human_agreement():
    human = agreement.compare({"a": A, "b": B}, {})["human"]
    assert human["n"] == 4
    assert human["pairs"] == [{"a": "a", "b": "b", "kappa": pytest.approx(0.5), "percent": pytest.approx(75.0)}]
    assert human["mean_kappa"] == pytest.approx(0.5)


def test_model_and_humans_use_the_same_messages():
    # The model skips c:4, the only message the labelers disagree on.
    preds = {i: A[i] for i in ("c:1", "c:2", "c:3")}
    out = agreement.compare({"a": A, "b": B}, {"m": preds})
    assert out["human"]["mean_kappa"] == pytest.approx(0.5)
    (model,) = out["models"]
    assert model["n"] == 3
    assert model["mean_kappa"] == pytest.approx(1.0)
    assert model["human_mean_kappa"] == pytest.approx(1.0)
    assert model["difference"] == pytest.approx(0.0)


def test_models_without_shared_messages_are_skipped():
    out = agreement.compare({"a": A, "b": B}, {"sample": {"msg_001": "joy"}})
    assert out["models"] == []
    assert out["skipped_models"] == ["sample"]


def test_undefined_kappa_is_none_not_nan():
    same = {"c:1": "neutral", "c:2": "neutral"}
    human = agreement.compare({"a": same, "b": same}, {})["human"]
    assert human["mean_kappa"] is None
    assert human["fleiss_kappa"] is None
    assert human["pairs"][0]["percent"] == 100.0
    json.dumps(human, allow_nan=False)


def test_ids_limit_the_comparison():
    out = agreement.compare({"a": A, "b": B}, {}, ids={"c:1", "c:2", "other:9"})
    assert out["human"]["n"] == 2
    assert out["requested_ids"] == 3


def test_one_person_with_two_datasets_is_one_labeler(tmp_path):
    _labels(tmp_path / "day1_lucas_w5.jsonl", "lucas", {"c:1": "joy"})
    _labels(tmp_path / "day2_lucas_w5.jsonl", "lucas", {"d:1": "fear"})
    _labels(tmp_path / "day1_lucas_w10.jsonl", "lucas", {"c:1": "anger"}, window=10)
    assert agreement.load_labels([tmp_path], 5) == {"lucas": {"c:1": "joy", "d:1": "fear"}}


@pytest.mark.parametrize("second, message", [
    ({"c:1": "anger"}, "two different labels"),
    ({"c:2": "happy"}, "unknown label"),
])
def test_bad_label_files_are_rejected(tmp_path, second, message):
    _labels(tmp_path / "x_lucas_w5.jsonl", "lucas", {"c:1": "joy"})
    _labels(tmp_path / "y_lucas_w5.jsonl", "lucas", second)
    with pytest.raises(SystemExit, match=message):
        agreement.load_labels([tmp_path], 5)


def test_wrong_window_is_rejected(tmp_path):
    _labels(tmp_path / "lucas_w5.jsonl", "lucas", {"c:1": "joy"}, window=10)
    with pytest.raises(SystemExit, match="window size 10"):
        agreement.load_labels([tmp_path], 5)


def test_tau_turns_weak_predictions_neutral(tmp_path):
    path = tmp_path / "m.jsonl"
    io.write_jsonl(path, [_prediction("c:1", "joy", 0.5), _prediction("c:2", "anger", 0.9)])
    assert agreement.load_predictions(path, 0.0) == {"c:1": "joy", "c:2": "anger"}
    assert agreement.load_predictions(path, 0.6) == {"c:1": "neutral", "c:2": "anger"}


def test_cli_json_is_parseable(tmp_path, monkeypatch, capsys):
    _labels(tmp_path / "a_w5.jsonl", "a", A)
    _labels(tmp_path / "b_w5.jsonl", "b", B)
    preds = tmp_path / "mymodel.jsonl"
    io.write_jsonl(preds, [_prediction(i, label) for i, label in A.items()])
    monkeypatch.setattr(sys, "argv", ["agreement", "--window", "5", "--labels", str(tmp_path / "a_w5.jsonl"),
                                      str(tmp_path / "b_w5.jsonl"), "--predictions", str(preds), "--json"])
    agreement.main()
    out = json.loads(capsys.readouterr().out)
    assert out["window"] == 5
    assert out["labelers"] == {"a": 4, "b": 4}
    assert out["models"][0]["model"] == "mymodel"
    assert out["models"][0]["mean_kappa"] == pytest.approx(0.75)  # 1.0 with a, 0.5 with b


def test_cli_needs_two_labelers(tmp_path, monkeypatch):
    _labels(tmp_path / "a_w5.jsonl", "a", A)
    monkeypatch.setattr(sys, "argv", ["agreement", "--window", "5", "--labels", str(tmp_path)])
    with pytest.raises(SystemExit, match="at least 2 labelers"):
        agreement.main()


def test_missing_default_folders_explain_what_is_needed(tmp_path, monkeypatch):
    missing = tmp_path / "nowhere"
    monkeypatch.setattr(agreement, "DEFAULT_LABELS", (missing,))
    monkeypatch.setattr(sys, "argv", ["agreement", "--window", "5"])
    with pytest.raises(SystemExit, match="at least 2 labelers.*window size 5.*nowhere"):
        agreement.main()
