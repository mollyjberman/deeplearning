import copy

import pytest
import torch

from physics_jepa.losses import SIGRegLoss, build_jepa_loss


def test_factory_builds_corrected_sigreg():
    assert isinstance(build_jepa_loss("sigreg"), SIGRegLoss)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_slices": 0}, "num_slices must be positive"),
        ({"sigreg_t_points": 1}, "t_points must be at least 2"),
        (
            {"sigreg_t_min": 1, "sigreg_t_max": 1},
            "t_min must be smaller",
        ),
        (
            {"sigreg_slice_chunk_size": 0},
            "slice_chunk_size must be positive",
        ),
    ],
)
def test_sigreg_configuration_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_jepa_loss("sigreg", **kwargs)


def test_sigreg_uses_sites_as_samples_and_channels_as_features():
    values = torch.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
    flattened = SIGRegLoss.flatten_sites(values)

    assert flattened.shape == (2 * 4 * 5 * 6, 3)
    torch.testing.assert_close(flattened[0], values[0, :, 0, 0, 0])
    torch.testing.assert_close(flattened[-1], values[-1, :, -1, -1, -1])


def test_sigreg_outputs_finite_branch_separated_losses_and_gradients():
    generator = torch.Generator().manual_seed(20)
    prediction = torch.randn(
        4, 8, 2, 3, 3, generator=generator, requires_grad=True
    )
    target = torch.randn(
        4, 8, 2, 3, 3, generator=generator, requires_grad=True
    )
    loss_fn = build_jepa_loss(
        "sigreg",
        sim_coeff=2,
        bcs_coeff=1,
        num_slices=16,
        sigreg_slice_chunk_size=4,
    )

    losses = loss_fn(prediction, target)

    assert set(losses) == {
        "loss",
        "repr_loss",
        "sigreg_loss",
        "sigreg_prediction_loss",
        "sigreg_target_loss",
    }
    assert all(value.ndim == 0 and torch.isfinite(value) for value in losses.values())
    torch.testing.assert_close(
        losses["sigreg_loss"],
        (losses["sigreg_prediction_loss"] + losses["sigreg_target_loss"]) / 2,
    )

    losses["loss"].backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()
    assert prediction.grad.abs().sum() > 0
    assert target.grad.abs().sum() > 0


def test_sigreg_prefers_standard_gaussian_to_collapsed_and_distorted_samples():
    generator = torch.Generator().manual_seed(21)
    gaussian = torch.randn(4096, 8, generator=generator)
    collapsed = torch.zeros_like(gaussian)
    shifted = gaussian + 2.0
    scaled = gaussian * 3.0
    low_rank = gaussian[:, :1].repeat(1, 8)
    loss_fn = SIGRegLoss(num_slices=128, slice_chunk_size=16, base_seed=9)
    directions = loss_fn.sample_directions(8, gaussian.device)

    scores = {
        "gaussian": loss_fn.distribution_loss(gaussian, directions),
        "collapsed": loss_fn.distribution_loss(collapsed, directions),
        "shifted": loss_fn.distribution_loss(shifted, directions),
        "scaled": loss_fn.distribution_loss(scaled, directions),
        "low_rank": loss_fn.distribution_loss(low_rank, directions),
    }

    for name in ("collapsed", "shifted", "scaled", "low_rank"):
        assert scores["gaussian"] < scores[name], (name, scores)


def test_sigreg_projection_state_advances_and_survives_state_dict_roundtrip():
    generator = torch.Generator().manual_seed(22)
    prediction = torch.randn(4, 4, 1, 2, 2, generator=generator)
    target = torch.randn(4, 4, 1, 2, 2, generator=generator)
    original = SIGRegLoss(num_slices=16, slice_chunk_size=4, base_seed=123)

    first = original(prediction, target)
    assert original.projection_step.item() == 1
    saved_state = copy.deepcopy(original.state_dict())

    restored = SIGRegLoss(num_slices=16, slice_chunk_size=4, base_seed=123)
    restored.load_state_dict(saved_state)
    assert restored.projection_step.item() == 1

    original_next = original(prediction, target)
    restored_next = restored(prediction, target)
    for name in original_next:
        torch.testing.assert_close(original_next[name], restored_next[name])
    assert not torch.equal(first["sigreg_loss"], original_next["sigreg_loss"])


def test_equal_seeds_reproduce_complete_projection_sequence():
    prediction = torch.randn(
        3, 4, 1, 2, 2, generator=torch.Generator().manual_seed(81)
    )
    target = torch.randn(
        3, 4, 1, 2, 2, generator=torch.Generator().manual_seed(82)
    )
    first = SIGRegLoss(num_slices=8, t_points=7, base_seed=91)
    second = SIGRegLoss(num_slices=8, t_points=7, base_seed=91)

    first_sequence = [first(prediction, target)["sigreg_loss"] for _ in range(3)]
    second_sequence = [second(prediction, target)["sigreg_loss"] for _ in range(3)]

    for left, right in zip(first_sequence, second_sequence):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert not torch.equal(first_sequence[0], first_sequence[1])


def test_sigreg_eval_does_not_advance_projection_sequence():
    loss_fn = SIGRegLoss(num_slices=4, t_points=5, base_seed=11)
    prediction = torch.randn(2, 4, 1, 2, 2)
    target = torch.randn(2, 4, 1, 2, 2)

    loss_fn.eval()
    first = loss_fn(prediction, target)["sigreg_loss"]
    second = loss_fn(prediction, target)["sigreg_loss"]

    assert loss_fn.projection_step.item() == 0
    torch.testing.assert_close(first, second, rtol=0, atol=0)

    loss_fn.train()
    loss_fn(prediction, target)
    assert loss_fn.projection_step.item() == 1


def test_sigreg_computes_statistics_in_float32_for_half_inputs():
    generator = torch.Generator().manual_seed(23)
    prediction = torch.randn(4, 4, 1, 2, 2, generator=generator).half()
    target = torch.randn(4, 4, 1, 2, 2, generator=generator).half()
    loss_fn = SIGRegLoss(num_slices=8, slice_chunk_size=4)

    losses = loss_fn(prediction, target)

    assert losses["sigreg_loss"].dtype == torch.float32
    assert torch.isfinite(losses["loss"])


def test_sigreg_integral_uses_normalized_standard_gaussian_weight():
    samples = torch.zeros(32, 1)
    loss_fn = SIGRegLoss(
        num_slices=1,
        t_min=-3,
        t_max=3,
        t_points=101,
        slice_chunk_size=1,
        base_seed=4,
    )
    directions = torch.ones(1, 1)
    grid = loss_fn.t_grid.float()
    target = torch.exp(-0.5 * grid.square())
    weight = target / torch.sqrt(grid.new_tensor(2 * torch.pi))
    expected = torch.trapz(weight * (1 - target).square(), grid)

    torch.testing.assert_close(
        loss_fn.distribution_loss(samples, directions), expected
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_sigreg_runs_on_cuda_with_finite_gradients():
    prediction = torch.randn(4, 8, 2, 3, 3, device="cuda", requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)
    loss_fn = SIGRegLoss(num_slices=16, slice_chunk_size=4).cuda()

    losses = loss_fn(prediction, target)
    losses["loss"].backward()

    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(prediction.grad).all()
    assert torch.isfinite(target.grad).all()
