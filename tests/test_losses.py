import pytest
import torch

import physics_jepa.losses.legacy_sigreg as legacy_module
import physics_jepa.losses.vicreg as vicreg_module
from physics_jepa.losses import BCS, build_jepa_loss, vicreg_loss
from physics_jepa.losses import vicreg_loss_3d
from tests.reference_vicreg import reference_vicreg_loss_3d


EXPECTED_VICREG_KEYS = {
    "loss",
    "repr_loss",
    "std_loss",
    "cov_loss",
    "std_loss_x",
    "std_loss_y",
    "cov_loss_x",
    "cov_loss_y",
}


def _assert_finite_scalar_dict(losses):
    assert losses
    for name, value in losses.items():
        assert isinstance(value, torch.Tensor), name
        assert value.ndim == 0, name
        assert torch.isfinite(value), name


def test_prediction_only_is_exact_scaled_mse():
    prediction = torch.tensor([1.0, 2.0]).reshape(1, 2, 1, 1, 1)
    target = torch.tensor([0.0, 4.0]).reshape(1, 2, 1, 1, 1)
    loss_fn = build_jepa_loss("none", sim_coeff=3)

    losses = loss_fn(prediction, target)

    expected_mse = torch.tensor(2.5)
    torch.testing.assert_close(losses["repr_loss"], expected_mse)
    torch.testing.assert_close(losses["loss"], 3 * expected_mse)


def test_refactored_vicreg_exactly_matches_frozen_baseline():
    generator = torch.Generator().manual_seed(101)
    prediction = torch.randn(3, 8, 2, 4, 4, generator=generator)
    target = torch.randn(3, 8, 2, 4, 4, generator=generator)

    torch.manual_seed(17)
    expected = reference_vicreg_loss_3d(
        prediction,
        target,
        sim_coeff=2,
        std_coeff=40,
        cov_coeff=2,
        n_chunks=5,
    )
    torch.manual_seed(17)
    actual = vicreg_loss_3d(
        prediction,
        target,
        sim_coeff=2,
        std_coeff=40,
        cov_coeff=2,
        n_chunks=5,
    )

    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_vicreg_outputs_are_finite_scalars_and_backpropagate():
    torch.manual_seed(1)
    prediction = torch.randn(4, 8, 2, 3, 3, requires_grad=True)
    target = torch.randn(4, 8, 2, 3, 3, requires_grad=True)
    loss_fn = build_jepa_loss(
        "vicreg",
        sim_coeff=2,
        std_coeff=40,
        cov_coeff=2,
    )

    losses = loss_fn(prediction, target)
    assert set(losses) == EXPECTED_VICREG_KEYS
    _assert_finite_scalar_dict(losses)

    losses["loss"].backward()
    assert prediction.grad is not None
    assert target.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert torch.isfinite(target.grad).all()
    assert prediction.grad.abs().sum() > 0
    assert target.grad.abs().sum() > 0


def test_vicreg_variance_detects_complete_collapse():
    constant = torch.zeros(16, 8, 2, 4, 4)
    generator = torch.Generator().manual_seed(2)
    gaussian = torch.randn(constant.shape, generator=generator)
    loss_fn = build_jepa_loss(
        "vicreg",
        sim_coeff=0,
        std_coeff=1,
        cov_coeff=0,
    )

    torch.manual_seed(11)
    collapsed_losses = loss_fn(constant, constant)
    torch.manual_seed(11)
    gaussian_losses = loss_fn(gaussian, gaussian)

    assert collapsed_losses["std_loss"] > 0.95
    assert gaussian_losses["std_loss"] < 0.1
    assert collapsed_losses["std_loss"] > gaussian_losses["std_loss"]


def test_vicreg_covariance_detects_redundant_dimensions():
    generator = torch.Generator().manual_seed(3)
    independent = torch.randn(4096, 8, generator=generator)
    base = torch.randn(4096, 1, generator=generator)
    duplicated = base.repeat(1, 8)

    independent_cov = vicreg_loss(
        independent,
        independent,
        sim_coeff=0,
        std_coeff=0,
        cov_coeff=1,
        num_groups=1,
    )[3]
    duplicated_cov = vicreg_loss(
        duplicated,
        duplicated,
        sim_coeff=0,
        std_coeff=0,
        cov_coeff=1,
        num_groups=1,
    )[3]

    assert duplicated_cov > independent_cov * 10


def test_vicreg_uses_sites_as_samples_and_channels_as_features(monkeypatch):
    captured_shapes = []
    original = vicreg_module.vicreg_loss

    def capture(x, y, *args, **kwargs):
        captured_shapes.append((tuple(x.shape), tuple(y.shape)))
        return original(x, y, *args, **kwargs)

    monkeypatch.setattr(vicreg_module, "vicreg_loss", capture)
    prediction = torch.randn(2, 8, 3, 4, 5)
    target = torch.randn_like(prediction)

    vicreg_module.vicreg_loss_3d(
        prediction,
        target,
        sim_coeff=1,
        std_coeff=1,
        cov_coeff=1,
        n_chunks=1,
    )

    assert captured_shapes == [((2 * 3 * 4 * 5, 8), (2 * 3 * 4 * 5, 8))]


def test_legacy_sigreg_outputs_are_finite_and_backpropagate():
    torch.manual_seed(4)
    prediction = torch.randn(8, 4, 1, 2, 2, requires_grad=True)
    target = torch.randn(8, 4, 1, 2, 2, requires_grad=True)
    loss_fn = build_jepa_loss(
        "legacy_sigreg",
        sim_coeff=2,
        bcs_coeff=1,
        num_slices=8,
    )

    losses = loss_fn(prediction, target)
    assert set(losses) == {"loss", "sim_loss", "bcs_loss"}
    _assert_finite_scalar_dict(losses)

    losses["loss"].backward()
    assert prediction.grad is not None
    assert target.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert torch.isfinite(target.grad).all()
    assert prediction.grad.abs().sum() > 0
    assert target.grad.abs().sum() > 0


def test_legacy_wrapper_repeats_projection_sequence_every_call():
    torch.manual_seed(5)
    prediction = torch.randn(8, 4, 1, 2, 2)
    target = torch.randn_like(prediction)
    loss_fn = build_jepa_loss(
        "legacy_sigreg",
        sim_coeff=2,
        bcs_coeff=1,
        num_slices=16,
    )

    first = loss_fn(prediction, target)
    second = loss_fn(prediction, target)

    # This exact equality documents the supplied implementation defect: the
    # wrapper reconstructs BCS, so BCS.step returns to zero on every call.
    for name in first:
        torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)


def test_legacy_sigreg_rejects_multi_process_use(monkeypatch):
    monkeypatch.setattr(legacy_module.dist, "is_available", lambda: True)
    monkeypatch.setattr(legacy_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(legacy_module.dist, "get_world_size", lambda: 2)
    loss_fn = build_jepa_loss("legacy_sigreg", num_slices=4)
    value = torch.zeros(2, 2, 1, 1, 1)

    with pytest.raises(RuntimeError, match="supported only on one process"):
        loss_fn(value, value)


def test_persistent_bcs_object_advances_projection_sequence():
    torch.manual_seed(6)
    x = torch.randn(16, 12)
    y = torch.randn_like(x)
    bcs = BCS(num_slices=32)

    first = bcs(x, y)
    second = bcs(x, y)

    assert bcs.step == 2
    assert not torch.equal(first, second)


def test_legacy_sigreg_flattens_full_video_per_batch_item(monkeypatch):
    captured = {}

    class CapturingBCS:
        def __init__(self, num_slices):
            captured["num_slices"] = num_slices

        def __call__(self, x, y):
            captured["x_shape"] = tuple(x.shape)
            captured["y_shape"] = tuple(y.shape)
            return x.new_zeros(())

    monkeypatch.setattr(legacy_module, "BCS", CapturingBCS)
    prediction = torch.randn(2, 3, 4, 5, 6)
    target = torch.randn_like(prediction)

    legacy_module.vicreg_loss_bcs(
        prediction,
        target,
        sim_coeff=1,
        bcs_coeff=1,
        num_slices=7,
    )

    expected_shape = (2, 4 * 5 * 6 * 3)
    assert captured == {
        "num_slices": 7,
        "x_shape": expected_shape,
        "y_shape": expected_shape,
    }


@pytest.mark.parametrize("name", ["none", "vicreg", "legacy_sigreg"])
def test_all_baseline_losses_handle_constant_embeddings(name):
    prediction = torch.zeros(8, 4, 1, 2, 2, requires_grad=True)
    target = torch.zeros_like(prediction, requires_grad=True)
    loss_fn = build_jepa_loss(name, num_slices=8)

    losses = loss_fn(prediction, target)

    _assert_finite_scalar_dict(losses)
