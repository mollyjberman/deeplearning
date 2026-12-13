import pytest
import torch

from physics_jepa.utils.device import resolve_device


def test_explicit_cpu_device():
    assert resolve_device("cpu") == torch.device("cpu")


def test_auto_device_returns_supported_backend():
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}


def test_unavailable_cuda_is_rejected(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")


def test_available_cuda_has_explicit_logical_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda", 0)
    assert resolve_device("cuda") == torch.device("cuda", 0)
