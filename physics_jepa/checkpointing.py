"""Atomic, full-state training checkpoints and reproducible restart helpers."""

import os
import pickle
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


CHECKPOINT_VERSION = 1
REQUIRED_KEYS = {
    "version",
    "components",
    "loss_module",
    "optimizer",
    "scheduler",
    "epoch",
    "batch_in_epoch",
    "global_step",
    "config",
    "rng",
    "metadata",
}


def unwrap_module(module):
    return module.module if hasattr(module, "module") else module


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") and torch.cuda.is_available():
        cuda_states = [
            torch.as_tensor(value, dtype=torch.uint8, device="cpu")
            for value in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def source_metadata(repository=None):
    repository = Path(repository or Path.cwd())

    def git(*args):
        result = subprocess.run(
            ["git", *args],
            cwd=repository,
            text=True,
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else "unavailable"

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
    }


def build_training_checkpoint(
    *,
    model_components,
    loss_module,
    optimizer,
    scheduler,
    epoch,
    batch_in_epoch,
    global_step,
    config,
    metadata=None,
):
    return {
        "version": CHECKPOINT_VERSION,
        "components": [
            unwrap_module(component).state_dict() for component in model_components
        ],
        "component_names": [
            unwrap_module(component).__class__.__name__
            for component in model_components
        ],
        "loss_module": (
            unwrap_module(loss_module).state_dict()
            if isinstance(loss_module, torch.nn.Module)
            else None
        ),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "batch_in_epoch": int(batch_in_epoch),
        "global_step": int(global_step),
        "config": config,
        "rng": capture_rng_state(),
        "metadata": dict(metadata or {}),
    }


def validate_checkpoint(checkpoint):
    missing = REQUIRED_KEYS.difference(checkpoint)
    if missing:
        raise ValueError(f"checkpoint is missing keys: {sorted(missing)}")
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version {checkpoint['version']!r}; "
            f"expected {CHECKPOINT_VERSION}"
        )
    if checkpoint["epoch"] < 0 or checkpoint["batch_in_epoch"] < 0:
        raise ValueError("checkpoint epoch and batch offset must be nonnegative")
    if checkpoint["global_step"] < 0:
        raise ValueError("checkpoint global_step must be nonnegative")
    return checkpoint


def atomic_save_checkpoint(checkpoint, path):
    """Write in the destination directory, fsync, then atomically rename."""

    validate_checkpoint(checkpoint)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_training_checkpoint(
    path,
    *,
    model_components,
    loss_module,
    optimizer,
    scheduler,
    map_location="cpu",
    restore_rng=True,
):
    checkpoint = validate_checkpoint(
        torch.load(path, map_location=map_location, weights_only=False)
    )
    if len(checkpoint["components"]) != len(model_components):
        raise ValueError("checkpoint component count does not match the model")
    for component, state in zip(model_components, checkpoint["components"]):
        unwrap_module(component).load_state_dict(state)
    if isinstance(loss_module, torch.nn.Module):
        if checkpoint["loss_module"] is None:
            raise ValueError("checkpoint has no loss-module state")
        unwrap_module(loss_module).load_state_dict(checkpoint["loss_module"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        if checkpoint["scheduler"] is None:
            raise ValueError("checkpoint has no scheduler state")
        scheduler.load_state_dict(checkpoint["scheduler"])
    if restore_rng:
        restore_rng_state(checkpoint["rng"])
    return checkpoint


def latest_valid_checkpoint(directory):
    """Return the newest readable full-state checkpoint, ignoring partial files."""

    directory = Path(directory)
    candidates = sorted(
        directory.glob("checkpoint-*.pt"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    for path in candidates:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            validate_checkpoint(checkpoint)
        except (
            OSError,
            RuntimeError,
            EOFError,
            ValueError,
            KeyError,
            pickle.UnpicklingError,
        ):
            continue
        return path
    return None
