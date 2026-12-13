import torch
import pytest

from physics_jepa.data_contracts import (
    TrajectoryBatchSampler,
    add_gaussian_noise_pair,
    deterministic_augmentation_seed,
    enforce_label_free_pretraining,
    format_jepa_sample,
    resolve_noise_standard_deviations,
)


def test_trajectory_sampler_groups_same_trajectory_without_labels():
    index = [
        ("a.h5", 0, 0), ("a.h5", 0, 1), ("a.h5", 0, 2), ("a.h5", 0, 3),
        ("b.h5", 1, 0), ("b.h5", 1, 1), ("b.h5", 1, 2), ("b.h5", 1, 3),
    ]
    sampler = TrajectoryBatchSampler(index, batch_size=4, group_size=2, seed=9)
    batches = list(sampler)
    assert len(batches) == 2
    for batch in batches:
        for start in (0, 2):
            keys = {(index[item][0], index[item][1]) for item in batch[start:start + 2]}
            assert len(keys) == 1


def test_trajectory_sampler_is_epoch_deterministic_and_validates_shape():
    index = [("a.h5", 0, step) for step in range(12)]
    sampler = TrajectoryBatchSampler(index, batch_size=4, group_size=2, seed=3)
    first = list(sampler)
    assert first == list(sampler)
    sampler.set_epoch(1)
    assert first != list(sampler)
    with pytest.raises(ValueError, match="divisible"):
        TrajectoryBatchSampler(index, batch_size=5, group_size=2)
from physics_jepa.utils.train_utils import (
    incomplete_gradient_scale,
    should_step_optimizer,
)


def test_pretraining_sample_does_not_expose_physical_labels():
    sample = format_jepa_sample(
        torch.zeros(1),
        torch.ones(1),
        include_labels=False,
        physical_params=[1.0, 2.0],
    )

    assert set(sample) == {"context", "target"}


def test_jepa_pretraining_rejects_label_access():
    with pytest.raises(ValueError, match="must not expose physical labels"):
        enforce_label_free_pretraining(
            stage="train", objective="jepa", include_labels=True
        )
    enforce_label_free_pretraining(
        stage="ft", objective="jepa", include_labels=True
    )


def test_finetuning_sample_exposes_physical_labels_only_when_requested():
    sample = format_jepa_sample(
        torch.zeros(1),
        torch.ones(1),
        include_labels=True,
        physical_params=[1.0, 2.0],
    )

    assert set(sample) == {"context", "target", "physical_params"}
    torch.testing.assert_close(sample["physical_params"], torch.tensor([1.0, 2.0]))


def test_noise_stream_is_deterministic_per_sample_and_changes_by_epoch():
    first_seed = deterministic_augmentation_seed(17, 0, 10, 3)
    repeated_seed = deterministic_augmentation_seed(17, 0, 10, 3)
    next_epoch_seed = deterministic_augmentation_seed(17, 1, 10, 3)
    first = torch.randn(8, generator=torch.Generator().manual_seed(first_seed))
    repeated = torch.randn(8, generator=torch.Generator().manual_seed(repeated_seed))
    next_epoch = torch.randn(
        8, generator=torch.Generator().manual_seed(next_epoch_seed)
    )

    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, next_epoch)


def test_legacy_pair_noise_is_bitwise_unchanged():
    context = torch.zeros(2, 3)
    target = torch.ones(2, 3)
    context_std, target_std = resolve_noise_standard_deviations(0.25)

    actual_context, actual_target = add_gaussian_noise_pair(
        context,
        target,
        context_std=context_std,
        target_std=target_std,
        generator=torch.Generator().manual_seed(91),
    )
    legacy_generator = torch.Generator().manual_seed(91)
    expected_context = context + torch.randn(
        context.shape, dtype=context.dtype, generator=legacy_generator
    ) * 0.25
    expected_target = target + torch.randn(
        target.shape, dtype=target.dtype, generator=legacy_generator
    ) * 0.25

    assert torch.equal(actual_context, expected_context)
    assert torch.equal(actual_target, expected_target)


def test_context_noise_can_leave_target_exactly_clean():
    context = torch.zeros(2, 3)
    target = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    noisy_context, clean_target = add_gaussian_noise_pair(
        context,
        target,
        context_std=0.1,
        target_std=0.0,
        generator=torch.Generator().manual_seed(5),
    )

    assert not torch.equal(noisy_context, context)
    assert torch.equal(clean_target, target)


def test_pair_noise_streams_do_not_depend_on_the_other_coefficient():
    context = torch.zeros(8)
    target = torch.zeros(8)

    both = add_gaussian_noise_pair(
        context,
        target,
        context_std=0.1,
        target_std=0.2,
        generator=torch.Generator().manual_seed(19),
    )
    context_only = add_gaussian_noise_pair(
        context,
        target,
        context_std=0.1,
        target_std=0.0,
        generator=torch.Generator().manual_seed(19),
    )
    target_only = add_gaussian_noise_pair(
        context,
        target,
        context_std=0.0,
        target_std=0.2,
        generator=torch.Generator().manual_seed(19),
    )

    assert torch.equal(both[0], context_only[0])
    assert torch.equal(both[1], target_only[1])
    assert torch.equal(context_only[1], target)
    assert torch.equal(target_only[0], context)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_noise_standard_deviations_are_rejected(value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        resolve_noise_standard_deviations(0.0, context_noise_std=value)


def test_gradient_accumulation_steps_after_full_window_not_batch_zero():
    boundaries = [should_step_optimizer(index, 4) for index in range(8)]
    assert boundaries == [False, False, False, True, False, False, False, True]


def test_incomplete_gradient_scale_recovers_partial_window_average():
    assert incomplete_gradient_scale(8, 4) == 1
    assert incomplete_gradient_scale(6, 4) == 2
    assert incomplete_gradient_scale(5, 4) == 4
