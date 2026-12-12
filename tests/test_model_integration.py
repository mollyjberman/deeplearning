import sys
import types
from pathlib import Path

import torch
from torch import nn
import pytest
import yaml


def _install_test_timm_stub_if_needed():
    try:
        import timm.models.layers  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class DropPath(nn.Identity):
        def __init__(self, drop_prob=0.0):
            super().__init__()
            self.drop_prob = drop_prob

    timm = types.ModuleType("timm")
    models = types.ModuleType("timm.models")
    layers = types.ModuleType("timm.models.layers")
    layers.DropPath = DropPath
    timm.models = models
    models.layers = layers
    sys.modules["timm"] = timm
    sys.modules["timm.models"] = models
    sys.modules["timm.models.layers"] = layers


_install_test_timm_stub_if_needed()

from physics_jepa.losses import DualHeadJEPALoss, SIGRegLoss, VICRegLoss  # noqa: E402
from physics_jepa.model import get_model_and_loss_cnn  # noqa: E402
from physics_jepa.utils.model_utils import CosineLRScheduler  # noqa: E402
from physics_jepa.utils.train_utils import optimizer_update_counts  # noqa: E402


def test_model_builder_wires_explicit_loss_selection():
    _, _, vicreg = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32],
        num_res_blocks=[1, 1, 1, 1],
        num_frames=4,
        in_chans=2,
        loss_name="vicreg",
    )
    _, _, sigreg = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32],
        num_res_blocks=[1, 1, 1, 1],
        num_frames=4,
        in_chans=2,
        loss_name="sigreg",
        num_slices=8,
        sigreg_slice_chunk_size=4,
    )

    assert isinstance(vicreg, VICRegLoss)
    assert isinstance(sigreg, SIGRegLoss)


def test_dual_head_builder_has_two_checkpointed_64d_heads():
    encoder, predictor, loss = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32],
        num_res_blocks=[1, 1, 1, 1],
        num_frames=4,
        in_chans=2,
        loss_name="dual_head",
        dual_head_dim=64,
        global_coeff=1,
        dynamic_coeff=1,
        num_slices=8,
        num_dynamic_samples=8,
    )
    values = torch.randn(2, 2, 4, 32, 32)
    latents = encoder(values)
    global_values, dynamic_values = encoder.project_heads(latents)
    assert global_values.shape[1] == 64
    assert dynamic_values.shape[1] == 64
    assert isinstance(loss, DualHeadJEPALoss)
    assert predictor(latents).shape == latents.shape


def test_active_matter_model_is_below_assignment_parameter_limit():
    encoder, predictor, _ = get_model_and_loss_cnn(
        dims=[16, 32, 64, 128, 128],
        num_res_blocks=[3, 3, 3, 9, 3],
        num_frames=4,
        in_chans=11,
        loss_name="vicreg",
    )
    encoder_parameters = sum(parameter.numel() for parameter in encoder.parameters())
    predictor_parameters = sum(
        parameter.numel() for parameter in predictor.parameters()
    )

    assert encoder_parameters == 2_056_304
    assert predictor_parameters == 801_664
    assert encoder_parameters + predictor_parameters < 100_000_000


def test_active_matter_config_exposes_corrected_sigreg_settings():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "train_activematter_fall26.yaml"
    )
    config = yaml.safe_load(config_path.read_text())

    assert config["model"]["loss"] == "vicreg"
    assert config["train"]["num_slices"] > 0
    assert config["train"]["sigreg_t_points"] >= 2
    assert config["train"]["sigreg_slice_chunk_size"] > 0
    assert config["train"]["save_every_steps"] > 0
    assert config["train"]["resume_from"] is None


def test_slurm_job_requests_requeue_signal_and_automatic_resume():
    job_path = Path(__file__).resolve().parents[1] / "jobs" / "train.slurm"
    job = job_path.read_text()

    assert "#SBATCH --requeue" in job
    assert "#SBATCH --signal=B:USR1@120" in job
    assert "trap handle_preemption USR1 TERM" in job
    assert "train.resume_from=$RESUME_FROM" in job
    assert "git rev-parse HEAD" in job


def test_update_count_respects_epoch_boundary_flushes():
    updates_per_epoch, total_updates, warmup_updates = optimizer_update_counts(
        batches_per_epoch=10,
        num_epochs=3,
        grad_accum_steps=4,
        warmup_epochs=1,
    )
    assert updates_per_epoch == 3
    assert total_updates == 9
    assert warmup_updates == 3


def test_cosine_scheduler_applies_each_lr_to_the_intended_update():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = CosineLRScheduler(
        optimizer,
        base_value=1.0,
        final_value=0.1,
        steps=5,
        warmup_steps=2,
        start_warmup_value=0.01,
    )
    used_learning_rates = []
    for _ in range(5):
        used_learning_rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert used_learning_rates == pytest.approx(scheduler.schedule.tolist())
    assert used_learning_rates[0] == pytest.approx(0.01)
    assert used_learning_rates[-1] == pytest.approx(0.1)


def test_sigreg_integration_step_uses_only_embeddings():
    _, _, loss_fn = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32],
        num_res_blocks=[1, 1, 1, 1],
        num_frames=4,
        in_chans=2,
        loss_name="sigreg",
        num_slices=8,
        sigreg_slice_chunk_size=4,
    )
    prediction = torch.randn(2, 32, 1, 2, 2, requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)

    losses = loss_fn(prediction, target)
    losses["loss"].backward()

    assert prediction.grad is not None
    assert target.grad is not None
