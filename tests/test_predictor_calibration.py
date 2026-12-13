import torch

from scripts.calibrate_frozen_predictor import state_fingerprint


def test_state_fingerprint_is_order_independent_and_value_sensitive():
    first = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    reordered = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    changed = {"a": torch.tensor([1.0]), "b": torch.tensor([3.0])}
    assert state_fingerprint(first) == state_fingerprint(reordered)
    assert state_fingerprint(first) != state_fingerprint(changed)
