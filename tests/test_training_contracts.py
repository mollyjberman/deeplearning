import torch
import pytest

from physics_jepa.data_contracts import (
    deterministic_augmentation_seed,
    enforce_label_free_pretraining,
    format_jepa_sample,
)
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


def test_gradient_accumulation_steps_after_full_window_not_batch_zero():
    boundaries = [should_step_optimizer(index, 4) for index in range(8)]
    assert boundaries == [False, False, False, True, False, False, False, True]


def test_incomplete_gradient_scale_recovers_partial_window_average():
    assert incomplete_gradient_scale(8, 4) == 1
    assert incomplete_gradient_scale(6, 4) == 2
    assert incomplete_gradient_scale(5, 4) == 4
