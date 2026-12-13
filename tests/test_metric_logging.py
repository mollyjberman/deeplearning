import json

import pytest
import torch

from physics_jepa.utils.train_utils import append_jsonl_metrics


def test_append_jsonl_metrics_preserves_history(tmp_path):
    path = tmp_path / "run" / "metrics.jsonl"
    append_jsonl_metrics(path, {"train/loss": torch.tensor(1.25)}, event="train_report")
    append_jsonl_metrics(path, {"val/loss": 0.75}, event="validation")

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["event"] for record in records] == ["train_report", "validation"]
    assert records[0]["train/loss"] == pytest.approx(1.25)
    assert records[1]["val/loss"] == pytest.approx(0.75)
    assert all(record["timestamp_utc"].endswith("+00:00") for record in records)


def test_append_jsonl_metrics_rejects_nonfinite_values(tmp_path):
    with pytest.raises(ValueError):
        append_jsonl_metrics(tmp_path / "metrics.jsonl", {"loss": float("nan")})
