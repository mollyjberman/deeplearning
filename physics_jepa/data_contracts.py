"""Dependency-light contracts shared by data loading and unit tests."""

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
