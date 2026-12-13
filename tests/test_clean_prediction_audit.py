import torch

from scripts.audit_clean_prediction import StreamingPredictionMetrics


def test_prediction_metrics_reports_persistence_skill_and_normalization():
    target = torch.tensor([[[0.0, 2.0]], [[2.0, 4.0]]])
    context = target + 2.0
    prediction = target + 1.0
    metrics = StreamingPredictionMetrics()
    metrics.update(prediction, target, context)
    result = metrics.compute()
    assert result["mse"] == 1.0
    assert result["persistence_mse"] == 4.0
    assert result["persistence_skill"] == 0.75
    assert result["normalized_mse"] == 0.5
    assert result["samples"] == 2


def test_prediction_metrics_can_stream_multiple_batches():
    metrics = StreamingPredictionMetrics()
    for offset in (0.0, 1.0):
        target = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) + offset
        metrics.update(target, target, target + 1.0)
    result = metrics.compute()
    assert result["mse"] == 0.0
    assert result["persistence_skill"] == 1.0
    assert result["channel_standardized_mse"] == 0.0
