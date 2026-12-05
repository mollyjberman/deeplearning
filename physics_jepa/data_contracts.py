"""Dependency-light contracts shared by data loading and unit tests."""

import torch


def enforce_label_free_pretraining(*, stage, objective, include_labels):
    if stage == "train" and objective == "jepa" and bool(include_labels):
        raise ValueError("JEPA pretraining must not expose physical labels")


def format_jepa_sample(context, target, *, include_labels, physical_params=None):
    sample = {"context": context, "target": target}
    if include_labels:
        if physical_params is None:
            raise ValueError("physical_params are required when include_labels is true")
        sample["physical_params"] = torch.as_tensor(physical_params)
    return sample


def deterministic_augmentation_seed(base_seed, epoch, dataset_size, sample_index):
    if int(epoch) < 0 or int(dataset_size) <= 0 or int(sample_index) < 0:
        raise ValueError("epoch/sample index must be nonnegative and dataset nonempty")
    return (
        int(base_seed)
        + int(epoch) * int(dataset_size)
        + int(sample_index)
    )
