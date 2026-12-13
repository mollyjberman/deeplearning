import torch
from torch import nn

from scripts.calibrate_frozen_predictor import (
    calibration_parameters,
    state_fingerprint,
)


def test_state_fingerprint_is_order_independent_and_value_sensitive():
    first = {"b": torch.tensor([2.0]), "a": torch.tensor([1.0])}
    reordered = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    changed = {"a": torch.tensor([1.0]), "b": torch.tensor([3.0])}
    assert state_fingerprint(first) == state_fingerprint(reordered)
    assert state_fingerprint(first) != state_fingerprint(changed)


def test_calibration_reenables_only_predictor_gradients():
    encoder = nn.Linear(3, 3)
    predictor = nn.Linear(3, 3)
    for parameter in encoder.parameters():
        parameter.requires_grad_(True)
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)

    trainable = calibration_parameters(encoder, predictor)

    assert not encoder.training
    assert predictor.training
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert trainable == list(predictor.parameters())
    assert all(parameter.requires_grad for parameter in trainable)
