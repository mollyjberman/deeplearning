import random

import numpy as np
import pytest
import torch
from torch import nn

from physics_jepa.checkpointing import (
    atomic_save_checkpoint,
    build_training_checkpoint,
    latest_valid_checkpoint,
    load_training_checkpoint,
    restore_rng_state,
)


def make_state(seed=50):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = nn.Linear(3, 2)
    loss_module = nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(loss_module.parameters()), lr=0.01
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)
    return model, loss_module, optimizer, scheduler


def update(state, batch):
    model, loss_module, optimizer, scheduler = state
    optimizer.zero_grad(set_to_none=True)
    output = loss_module(model(batch)).square().mean()
    output.backward()
    optimizer.step()
    scheduler.step()
    return float(output.detach())


def assert_nested_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for lvalue, rvalue in zip(left, right):
            assert_nested_equal(lvalue, rvalue)
    elif torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    else:
        assert left == right


def test_atomic_checkpoint_contains_and_restores_full_state(tmp_path):
    state = make_state()
    batch = torch.randn(4, 3)
    update(state, batch)
    checkpoint = build_training_checkpoint(
        model_components=[state[0]],
        loss_module=state[1],
        optimizer=state[2],
        scheduler=state[3],
        epoch=2,
        batch_in_epoch=7,
        global_step=19,
        config={"model": {"loss": "hierarchical_sigreg"}},
        metadata={"git_commit": "abc"},
    )
    path = atomic_save_checkpoint(checkpoint, tmp_path / "checkpoint-19.pt")
    assert path.exists()
    assert not list(tmp_path.glob("*.tmp"))

    restored = make_state(seed=999)
    loaded = load_training_checkpoint(
        path,
        model_components=[restored[0]],
        loss_module=restored[1],
        optimizer=restored[2],
        scheduler=restored[3],
    )
    assert loaded["epoch"] == 2
    assert loaded["batch_in_epoch"] == 7
    assert loaded["global_step"] == 19
    assert_nested_equal(state[0].state_dict(), restored[0].state_dict())
    assert_nested_equal(state[1].state_dict(), restored[1].state_dict())
    assert_nested_equal(state[2].state_dict(), restored[2].state_dict())
    assert_nested_equal(state[3].state_dict(), restored[3].state_dict())


def test_interrupted_and_uninterrupted_updates_are_identical(tmp_path):
    batches = [
        torch.randn(5, 3, generator=torch.Generator().manual_seed(seed))
        for seed in range(8)
    ]
    uninterrupted = make_state(seed=51)
    interrupted = make_state(seed=51)
    for batch in batches:
        update(uninterrupted, batch)
    for batch in batches[:3]:
        update(interrupted, batch)

    path = atomic_save_checkpoint(
        build_training_checkpoint(
            model_components=[interrupted[0]],
            loss_module=interrupted[1],
            optimizer=interrupted[2],
            scheduler=interrupted[3],
            epoch=0,
            batch_in_epoch=3,
            global_step=3,
            config={},
        ),
        tmp_path / "checkpoint-3.pt",
    )
    resumed = make_state(seed=999)
    load_training_checkpoint(
        path,
        model_components=[resumed[0]],
        loss_module=resumed[1],
        optimizer=resumed[2],
        scheduler=resumed[3],
    )
    for batch in batches[3:]:
        update(resumed, batch)

    assert_nested_equal(uninterrupted[0].state_dict(), resumed[0].state_dict())
    assert_nested_equal(uninterrupted[1].state_dict(), resumed[1].state_dict())
    assert_nested_equal(uninterrupted[2].state_dict(), resumed[2].state_dict())
    assert_nested_equal(uninterrupted[3].state_dict(), resumed[3].state_dict())


def test_rng_streams_continue_exactly_after_resume(tmp_path):
    state = make_state(seed=52)
    path = atomic_save_checkpoint(
        build_training_checkpoint(
            model_components=[state[0]],
            loss_module=state[1],
            optimizer=state[2],
            scheduler=state[3],
            epoch=0,
            batch_in_epoch=0,
            global_step=0,
            config={},
        ),
        tmp_path / "checkpoint-0.pt",
    )
    expected = (random.random(), np.random.rand(), torch.rand(3))
    load_training_checkpoint(
        path,
        model_components=[state[0]],
        loss_module=state[1],
        optimizer=state[2],
        scheduler=state[3],
    )
    actual = (random.random(), np.random.rand(), torch.rand(3))
    assert expected[:2] == actual[:2]
    torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)


def test_cuda_rng_state_is_normalized_to_cpu_bytes(monkeypatch):
    state = build_training_checkpoint(
        model_components=[make_state()[0]],
        loss_module=make_state()[1],
        optimizer=make_state()[2],
        scheduler=make_state()[3],
        epoch=0,
        batch_in_epoch=0,
        global_step=0,
        config={},
    )["rng"]
    state["cuda"] = [np.asarray([1, 2, 3], dtype=np.uint8)]
    observed = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", observed.append)
    restore_rng_state(state)
    assert len(observed) == 1
    assert all(value.device.type == "cpu" for value in observed[0])
    assert all(value.dtype == torch.uint8 for value in observed[0])


def test_latest_valid_checkpoint_skips_corrupt_and_partial_files(tmp_path):
    state = make_state()
    valid = atomic_save_checkpoint(
        build_training_checkpoint(
            model_components=[state[0]],
            loss_module=state[1],
            optimizer=state[2],
            scheduler=state[3],
            epoch=0,
            batch_in_epoch=1,
            global_step=1,
            config={},
        ),
        tmp_path / "checkpoint-000001.pt",
    )
    corrupt = tmp_path / "checkpoint-999999.pt"
    corrupt.write_bytes(b"not a checkpoint")
    (tmp_path / ".checkpoint-999999.pt.tmp").write_bytes(b"partial")
    assert latest_valid_checkpoint(tmp_path) == valid


def test_loader_rejects_missing_required_state(tmp_path):
    path = tmp_path / "checkpoint-bad.pt"
    torch.save({"version": 1}, path)
    state = make_state()
    with pytest.raises(ValueError, match="missing keys"):
        load_training_checkpoint(
            path,
            model_components=[state[0]],
            loss_module=state[1],
            optimizer=state[2],
            scheduler=state[3],
        )
