import copy

import pytest
import torch
import torch.nn.functional as F

from physics_jepa.losses import HierarchicalSIGRegLoss, build_jepa_loss


def make_latents(seed=30, requires_grad=False):
    generator = torch.Generator().manual_seed(seed)
    tensors = [torch.randn(3, 6, 2, 4, 4, generator=generator) for _ in range(3)]
    if requires_grad:
        tensors = [value.requires_grad_() for value in tensors]
    return tensors


def test_factory_builds_hierarchical_sigreg():
    loss = build_jepa_loss(
        "hierarchical_sigreg", global_coeff=1, local_coeff=2, dynamic_coeff=3
    )
    assert isinstance(loss, HierarchicalSIGRegLoss)
    assert (loss.global_coeff, loss.local_coeff, loss.dynamic_coeff) == (1, 2, 3)


def test_factory_builds_hierarchical_hybrid_with_global_vicreg():
    loss = build_jepa_loss(
        "hierarchical_hybrid",
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        std_coeff=7,
        cov_coeff=3,
    )
    assert isinstance(loss, HierarchicalSIGRegLoss)
    assert loss.global_type == "vicreg"
    assert loss.global_std_coeff == 7
    assert loss.global_cov_coeff == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dynamic_type": "temporal"}, "Unknown dynamic_type"),
        ({"global_coeff": -1}, "global_coeff must be nonnegative"),
        ({"local_coeff": -1}, "local_coeff must be nonnegative"),
        ({"dynamic_coeff": -1}, "dynamic_coeff must be nonnegative"),
        ({"num_local_samples": 0}, "num_local_samples must be positive"),
        ({"num_dynamic_samples": 0}, "num_dynamic_samples must be positive"),
        ({"dynamic_variance_gamma": -1}, "variance_gamma must be nonnegative"),
        ({"sigreg_eps": 0}, "eps must be positive"),
    ],
)
def test_hierarchical_configuration_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_jepa_loss("hierarchical_sigreg", **kwargs)


def test_hierarchical_rejects_unknown_global_type():
    with pytest.raises(ValueError, match="Unknown global_type"):
        HierarchicalSIGRegLoss(global_type="isotropic")


def test_disabled_hierarchy_is_exact_prediction_objective_without_context():
    prediction, target, _ = make_latents()
    losses = HierarchicalSIGRegLoss(sim_coeff=2.5)(prediction, target)
    expected = F.mse_loss(prediction, target)
    torch.testing.assert_close(losses["repr_loss"], expected)
    torch.testing.assert_close(losses["loss"], 2.5 * expected)
    torch.testing.assert_close(losses["anticollapse_loss"], expected.new_zeros(()))


def test_dynamic_term_requires_context_but_static_terms_do_not():
    prediction, target, _ = make_latents()
    static_loss = HierarchicalSIGRegLoss(
        global_coeff=1, local_coeff=1, num_slices=8
    )
    assert torch.isfinite(static_loss(prediction, target)["loss"])
    with pytest.raises(ValueError, match="context embeddings are required"):
        HierarchicalSIGRegLoss(dynamic_coeff=1)(prediction, target)


def test_global_term_pools_all_latent_sites(monkeypatch):
    prediction, target, _ = make_latents()
    loss_fn = HierarchicalSIGRegLoss(global_coeff=1, num_slices=8)
    observed = []

    def capture(prediction_samples, target_samples):
        observed.append((prediction_samples.shape, target_samples.shape))
        zero = prediction_samples.sum() * 0
        return zero, zero, zero

    monkeypatch.setattr(loss_fn.global_sigreg, "two_branch_distribution_loss", capture)
    loss_fn(prediction, target)
    assert observed == [(torch.Size([3, 6]), torch.Size([3, 6]))]


def test_hybrid_global_vicreg_uses_pooled_vectors_and_reports_components(monkeypatch):
    prediction, target, context = make_latents(requires_grad=True)
    loss_fn = HierarchicalSIGRegLoss(
        global_type="vicreg",
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        num_slices=8,
        num_local_samples=17,
        num_dynamic_samples=19,
    )
    observed = []

    def capture(x, y, **kwargs):
        observed.append((x.shape, y.shape, kwargs))
        zero = (x.sum() + y.sum()) * 0
        one = zero + 1
        return one, zero, one, one, one, one, one, one

    monkeypatch.setattr("physics_jepa.losses.hierarchical.vicreg_loss", capture)
    losses = loss_fn(prediction, target, context=context)
    losses["loss"].backward()
    assert observed[0][0:2] == (torch.Size([3, 6]), torch.Size([3, 6]))
    assert observed[0][2]["sim_coeff"] == 0
    assert {"global_std_loss", "global_cov_loss"}.issubset(losses)
    for value in (prediction, target, context):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_hybrid_forward_has_no_label_input():
    prediction, target, context = make_latents()
    loss_fn = build_jepa_loss(
        "hierarchical_hybrid",
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        num_slices=8,
        num_local_samples=16,
        num_dynamic_samples=16,
    )
    losses = loss_fn(prediction, target, context=context)
    assert torch.isfinite(losses["loss"])


def test_hybrid_sampling_and_projection_state_is_checkpointable():
    prediction, target, context = make_latents()
    original = build_jepa_loss(
        "hierarchical_hybrid",
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        num_slices=8,
        num_local_samples=17,
        num_dynamic_samples=19,
        sigreg_slice_chunk_size=4,
        sigreg_seed=91,
    )
    original(prediction, target, context=context)
    restored = copy.deepcopy(original)
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    first = original(prediction, target, context=context)
    second = restored(prediction, target, context=context)
    for name in first:
        torch.testing.assert_close(first[name], second[name])


def test_local_term_uses_bounded_sites_as_samples(monkeypatch):
    prediction, target, _ = make_latents()
    loss_fn = HierarchicalSIGRegLoss(
        local_coeff=1, num_local_samples=17, num_slices=8
    )
    observed = []

    def capture(prediction_samples, target_samples):
        observed.append((prediction_samples.shape, target_samples.shape))
        zero = prediction_samples.sum() * 0
        return zero, zero, zero

    monkeypatch.setattr(loss_fn.local_sigreg, "two_branch_distribution_loss", capture)
    loss_fn(prediction, target)
    assert observed == [(torch.Size([17, 6]), torch.Size([17, 6]))]


def test_local_subsampling_is_bounded_and_seed_reproducible():
    first = HierarchicalSIGRegLoss(
        local_coeff=1, num_local_samples=11, num_slices=4, base_seed=73
    )
    second = HierarchicalSIGRegLoss(
        local_coeff=1, num_local_samples=11, num_slices=4, base_seed=73
    )

    left = first._sample_indices(100, 11, torch.device("cpu"), 40_000)
    right = second._sample_indices(100, 11, torch.device("cpu"), 40_000)

    assert left.shape == (11,)
    assert left.unique().numel() == 11
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_dynamic_samples_are_context_to_target_window_transitions():
    prediction, target, context = make_latents()
    loss_fn = HierarchicalSIGRegLoss(num_dynamic_samples=10_000)
    prediction_delta, target_delta = loss_fn._transition_samples(
        prediction, target, context
    )
    torch.testing.assert_close(
        prediction_delta, loss_fn._flatten_sites(prediction - context)
    )
    torch.testing.assert_close(target_delta, loss_fn._flatten_sites(target - context))


def test_dynamic_variance_penalizes_collapsed_transitions_more():
    loss_fn = HierarchicalSIGRegLoss(dynamic_coeff=1, variance_gamma=1)
    collapsed = torch.zeros(4096, 6)
    varied = torch.randn(4096, 6, generator=torch.Generator().manual_seed(31))
    collapsed_loss = loss_fn._dynamic_variance_loss(collapsed, collapsed)
    varied_loss = loss_fn._dynamic_variance_loss(varied, varied)
    assert collapsed_loss > varied_loss
    assert varied_loss < 0.03


@pytest.mark.parametrize("dynamic_type", ["variance", "sigreg"])
def test_all_hierarchical_terms_are_finite_and_differentiable(dynamic_type):
    prediction, target, context = make_latents(requires_grad=True)
    loss_fn = HierarchicalSIGRegLoss(
        sim_coeff=2,
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        dynamic_type=dynamic_type,
        num_slices=8,
        num_local_samples=32,
        num_dynamic_samples=32,
        slice_chunk_size=4,
    )
    losses = loss_fn(prediction, target, context=context)
    losses["loss"].backward()
    for name in (
        "loss", "repr_loss", "anticollapse_loss", "global_loss",
        "local_loss", "dynamic_loss",
    ):
        assert losses[name].ndim == 0 and torch.isfinite(losses[name])
    for value in (prediction, target, context):
        assert value.grad is not None and torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0


def test_hierarchical_sampling_state_survives_state_dict_roundtrip():
    prediction, target, context = make_latents()
    original = HierarchicalSIGRegLoss(
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        dynamic_type="sigreg",
        num_slices=8,
        num_local_samples=17,
        num_dynamic_samples=19,
        slice_chunk_size=4,
        base_seed=44,
    )
    original(prediction, target, context=context)
    saved_state = copy.deepcopy(original.state_dict())
    restored = copy.deepcopy(original)
    restored.load_state_dict(saved_state)
    original_next = original(prediction, target, context=context)
    restored_next = restored(prediction, target, context=context)
    for name in original_next:
        torch.testing.assert_close(original_next[name], restored_next[name])
    assert restored.sampling_step.item() == 2


def test_hierarchical_eval_does_not_advance_sampling_state():
    prediction, target, context = make_latents()
    loss_fn = HierarchicalSIGRegLoss(
        local_coeff=1,
        dynamic_coeff=1,
        num_slices=4,
        num_local_samples=4,
        num_dynamic_samples=4,
        t_points=5,
    )

    loss_fn.eval()
    loss_fn(prediction, target, context=context)
    assert loss_fn.sampling_step.item() == 0
    assert loss_fn.local_sigreg.projection_step.item() == 0

    loss_fn.train()
    loss_fn(prediction, target, context=context)
    assert loss_fn.sampling_step.item() == 1
    assert loss_fn.local_sigreg.projection_step.item() == 1


def test_zero_coefficients_remove_all_gradient_contributions():
    prediction, target, context = make_latents(requires_grad=True)
    loss_fn = HierarchicalSIGRegLoss(
        sim_coeff=0,
        global_coeff=0,
        local_coeff=0,
        dynamic_coeff=0,
    )

    loss_fn(prediction, target, context=context)["loss"].backward()

    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
    torch.testing.assert_close(target.grad, torch.zeros_like(target))
    assert context.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_hierarchical_loss_runs_on_cuda_with_finite_gradients():
    prediction, target, context = [
        value.cuda().requires_grad_() for value in make_latents()
    ]
    loss_fn = HierarchicalSIGRegLoss(
        global_coeff=1,
        local_coeff=1,
        dynamic_coeff=1,
        num_slices=8,
        num_local_samples=16,
        num_dynamic_samples=16,
        slice_chunk_size=4,
    ).cuda()

    loss = loss_fn(prediction, target, context=context)["loss"]
    loss.backward()

    assert torch.isfinite(loss)
    for value in (prediction, target, context):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_site_vicreg_hybrid_reports_geometry_terms_and_backpropagates():
    loss_fn = build_jepa_loss(
        "hierarchical_site_vicreg",
        sim_coeff=2, global_coeff=1, local_coeff=1, dynamic_coeff=1,
        site_vicreg_coeff=0.5, std_coeff=1, cov_coeff=1,
        num_slices=8, num_local_samples=16, num_dynamic_samples=16,
        sigreg_slice_chunk_size=4,
    )
    prediction, target, context = make_latents(requires_grad=True)
    metrics = loss_fn(prediction, target, context=context)
    metrics["loss"].backward()
    assert prediction.grad is not None
    assert metrics["site_vicreg_loss"] > 0
    assert "site_vicreg_std_loss" in metrics
    assert "site_vicreg_cov_loss" in metrics


def test_site_only_comparator_is_prediction_plus_sampled_vicreg():
    loss_fn = build_jepa_loss(
        "hierarchical_site_vicreg",
        sim_coeff=2,
        global_coeff=0,
        local_coeff=0,
        dynamic_coeff=0,
        site_vicreg_coeff=1,
        std_coeff=40,
        cov_coeff=2,
        num_local_samples=16,
    )
    prediction, target, context = make_latents(requires_grad=True)
    metrics = loss_fn(prediction, target, context=context)

    zero = metrics["global_loss"].new_zeros(())
    torch.testing.assert_close(metrics["global_loss"], zero)
    torch.testing.assert_close(metrics["local_loss"], zero)
    torch.testing.assert_close(metrics["dynamic_loss"], zero)
    torch.testing.assert_close(
        metrics["loss"], 2 * metrics["repr_loss"] + metrics["site_vicreg_loss"]
    )
    metrics["loss"].backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()
    assert target.grad is not None and torch.isfinite(target.grad).all()


def test_context_target_site_vicreg_does_not_regularize_prediction():
    loss_fn = build_jepa_loss(
        "hierarchical_site_vicreg",
        sim_coeff=0,
        site_vicreg_coeff=1,
        site_vicreg_scope="context_target",
        std_coeff=1,
        cov_coeff=1,
        num_local_samples=16,
    )
    prediction, target, context = make_latents(requires_grad=True)
    metrics = loss_fn(prediction, target, context=context)
    metrics["loss"].backward()
    assert prediction.grad is None or torch.count_nonzero(prediction.grad) == 0
    assert context.grad is not None and torch.count_nonzero(context.grad) > 0
    assert target.grad is not None and torch.count_nonzero(target.grad) > 0


def test_site_vicreg_ramp_reaches_configured_coefficient():
    loss_fn = build_jepa_loss(
        "hierarchical_site_vicreg",
        sim_coeff=0,
        site_vicreg_coeff=1,
        site_vicreg_ramp_steps=2,
        std_coeff=1,
        cov_coeff=1,
        num_local_samples=16,
    )
    prediction, target, context = make_latents()
    first = loss_fn(prediction, target, context=context)
    second = loss_fn(prediction, target, context=context)
    assert first["site_vicreg_effective_coeff"] == 0.5
    assert second["site_vicreg_effective_coeff"] == 1.0
