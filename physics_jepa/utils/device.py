"""Portable device selection for local development and cluster training."""

import torch


def mps_is_available():
    """Return whether PyTorch can execute on Apple Metal."""

    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
    )


def resolve_device(requested="auto"):
    """Resolve ``auto`` as CUDA, then MPS, then CPU and validate requests."""

    requested = "auto" if requested is None else str(requested).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            # Slurm exposes the assigned accelerator as logical device zero.
            # Keep the index explicit because torch.cuda.set_device rejects a
            # generic ``torch.device("cuda")`` on supported PyTorch releases.
            return torch.device("cuda", 0)
        if mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)
    if device.type == "mps" and not mps_is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def empty_device_cache(device):
    """Release allocator caches when the selected backend supports it."""

    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
