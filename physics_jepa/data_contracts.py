"""Dependency-light contracts shared by data loading and unit tests."""

import math

import torch
from torch.utils.data import Sampler


class TrajectoryBatchSampler(Sampler):
    """Yield batches containing fixed-size groups from the same trajectory."""

    def __init__(self, index, *, batch_size, group_size, seed=0, drop_last=True):
        if int(group_size) < 2:
            raise ValueError("trajectory group_size must be at least two")
        if int(batch_size) % int(group_size):
            raise ValueError("batch_size must be divisible by trajectory group_size")
        self.batch_size = int(batch_size)
        self.group_size = int(group_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        groups = {}
        for position, (file_id, object_id, _t0) in enumerate(index):
            groups.setdefault((str(file_id), int(object_id)), []).append(position)
        self.groups = [values for values in groups.values() if len(values) >= self.group_size]
        if not self.groups:
            raise ValueError("no trajectory has enough windows for the requested group size")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _batches(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        chunks = []
        for indices in self.groups:
            order = torch.randperm(len(indices), generator=generator).tolist()
            shuffled = [indices[item] for item in order]
            chunks.extend(
                shuffled[start : start + self.group_size]
                for start in range(0, len(shuffled) - self.group_size + 1, self.group_size)
            )
        order = torch.randperm(len(chunks), generator=generator).tolist()
        chunks = [chunks[item] for item in order]
        groups_per_batch = self.batch_size // self.group_size
        batches = []
        for start in range(0, len(chunks), groups_per_batch):
            selected = chunks[start : start + groups_per_batch]
            batch = [index for group in selected for index in group]
            if len(batch) == self.batch_size or not self.drop_last:
                batches.append(batch)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


def enforce_label_free_pretraining(*, stage, objective, include_labels):
    if stage == "train" and objective == "jepa" and bool(include_labels):
        raise ValueError("JEPA pretraining must not expose physical labels")


def format_jepa_sample(
    context,
    target,
    *,
    include_labels,
    physical_params=None,
    trajectory_id=None,
    window_t0=None,
):
    sample = {"context": context, "target": target}
    if trajectory_id is not None:
        sample["trajectory_id"] = str(trajectory_id)
    if window_t0 is not None:
        sample["window_t0"] = int(window_t0)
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


def resolve_noise_standard_deviations(
    noise_std,
    context_noise_std=None,
    target_noise_std=None,
):
    """Resolve per-stream noise while preserving the legacy shared setting."""

    shared = float(noise_std)
    context = shared if context_noise_std is None else float(context_noise_std)
    target = shared if target_noise_std is None else float(target_noise_std)
    values = (shared, context, target)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("noise standard deviations must be finite and nonnegative")
    return context, target


def add_gaussian_noise_pair(
    context,
    target,
    *,
    context_std,
    target_std,
    generator,
):
    """Add deterministic Gaussian noise independently to a JEPA input pair.

    Both random tensors are drawn in the historical context-then-target order
    whenever either stream is noisy. Consequently, the legacy shared-noise
    path is numerically unchanged and changing one standard deviation does not
    change the other stream's random realization.
    """

    context_std, target_std = resolve_noise_standard_deviations(
        0.0,
        context_noise_std=context_std,
        target_noise_std=target_std,
    )
    if context_std == 0 and target_std == 0:
        return context, target

    context_noise = torch.randn(
        context.shape,
        dtype=context.dtype,
        generator=generator,
    )
    target_noise = torch.randn(
        target.shape,
        dtype=target.dtype,
        generator=generator,
    )
    if context_std > 0:
        context = context + context_noise * context_std
    if target_std > 0:
        target = target + target_noise * target_std
    return context, target
