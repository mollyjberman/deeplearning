import pytest
import torch

from physics_jepa.losses.factory import build_jepa_loss
from physics_jepa.losses.research_variants import (
    DifferenceInnovationLoss,
    FlowAlignedLocalLoss,
    SlowFastSVRegLoss,
)


def latents(requires_grad=False):
    generator = torch.Generator().manual_seed(17)
    values = [
        torch.randn(4, 8, 1, 3, 3, generator=generator)
        for _ in range(3)
    ]
    if requires_grad:
        values = [value.requires_grad_() for value in values]
    return values


@pytest.mark.parametrize(
    "name,cls",
    [
        ("slow_fast_svreg", SlowFastSVRegLoss),
        ("flow_aligned", FlowAlignedLocalLoss),
        ("difference_innovation", DifferenceInnovationLoss),
    ],
)
def test_factory_builds_explicit_research_variants(name, cls):
    assert isinstance(build_jepa_loss(name, num_slices=8), cls)


def test_slow_fast_split_is_finite_and_differentiable():
    prediction, target, context = latents(requires_grad=True)
    loss_fn = SlowFastSVRegLoss(
        slow_fraction=0.25,
        slow_coeff=0.1,
        num_slices=8,
    )
    losses = loss_fn(prediction, target, context=context)
    assert {"slow_loss", "fast_loss", "svreg_loss"}.issubset(losses)
    losses["loss"].backward()
    for value in (prediction, target, context):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_slow_loss_is_scale_normalized():
    _, target, context = latents()
    loss_fn = SlowFastSVRegLoss(num_slices=8)
    first = loss_fn._slow_loss(context[:, :2], target[:, :2])
    second = loss_fn._slow_loss(context[:, :2] * 7, target[:, :2] * 7)
    torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-4)


def test_flow_alignment_uses_configured_velocity_channels():
    prediction, target, context = latents(requires_grad=True)
    raw = torch.zeros(4, 11, 4, 12, 12)
    raw[:, 1, -1] = 0.5
    raw[:, 2, -1] = -0.25
    loss_fn = FlowAlignedLocalLoss(
        velocity_start_channel=1,
        flow_scale=1,
        num_slices=8,
    )
    losses = loss_fn(
        prediction,
        target,
        context=context,
        raw_context=raw,
    )
    assert torch.isfinite(losses["flow_loss"])
    losses["loss"].backward()
    assert context.grad is not None and target.grad is not None


def test_innovation_target_is_stop_gradient():
    prediction, target, context = latents(requires_grad=True)
    difference = torch.randn_like(prediction, requires_grad=True)
    loss_fn = DifferenceInnovationLoss(num_slices=8)
    loss_fn(
        prediction,
        target,
        context=context,
        difference_embedding=difference,
    )["loss"].backward()
    assert difference.grad is None
    assert prediction.grad is not None and context.grad is not None


def test_innovation_accepts_encoder_output_without_singleton_time_axis():
    prediction, target, context = latents(requires_grad=True)
    difference = torch.randn(4, 8, 3, 3, requires_grad=True)
    loss_fn = DifferenceInnovationLoss(num_slices=8)
    losses = loss_fn(
        prediction,
        target,
        context=context,
        difference_embedding=difference,
    )
    assert torch.isfinite(losses["innovation_loss"])
    losses["loss"].backward()
    assert difference.grad is None


def test_research_projection_state_is_checkpointable_and_eval_observational():
    prediction, target, context = latents()
    loss_fn = SlowFastSVRegLoss(num_slices=8)
    loss_fn.eval()
    loss_fn(prediction, target, context=context)
    assert loss_fn.svreg.projection_step.item() == 0
    loss_fn.train()
    loss_fn(prediction, target, context=context)
    state = loss_fn.state_dict()
    restored = SlowFastSVRegLoss(num_slices=8)
    restored.load_state_dict(state)
    assert restored.svreg.projection_step.item() == 1
