"""Frozen pre-refactor VICReg formulas used only for regression testing."""

from collections import defaultdict

import torch
import torch.nn.functional as F


def reference_vicreg_loss(
    x,
    y,
    sim_coeff,
    std_coeff,
    cov_coeff,
    num_groups=8,
    fp32_stats=True,
    zscore_for_cov=False,
    adaptive_cov_scale=False,
):
    n_samples, n_features = x.shape
    assert n_features % num_groups == 0
    group_features = n_features // num_groups

    def off_diagonal(matrix):
        n, m = matrix.shape
        assert n == m
        return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    repr_loss = F.mse_loss(x, y)
    xs = x.float() if fp32_stats else x
    ys = y.float() if fp32_stats else y
    xs = xs - xs.mean(dim=0)
    ys = ys - ys.mean(dim=0)
    std_x = torch.sqrt(xs.var(dim=0, unbiased=False) + 1e-4)
    std_y = torch.sqrt(ys.var(dim=0, unbiased=False) + 1e-4)
    std_loss_x = torch.mean(F.relu(1.0 - std_x)) / 2.0
    std_loss_y = torch.mean(F.relu(1.0 - std_y)) / 2.0
    std_loss = std_loss_x + std_loss_y

    if zscore_for_cov:
        xs = xs / std_x.detach().clamp_min(1e-3)
        ys = ys / std_y.detach().clamp_min(1e-3)

    cov_loss_x = xs.new_tensor(0.0)
    cov_loss_y = ys.new_tensor(0.0)
    scale = (
        min(1.0, float(n_samples) / float(8 * group_features))
        if adaptive_cov_scale
        else 1.0
    )

    for group in range(num_groups):
        start = group * group_features
        stop = (group + 1) * group_features
        x_group = xs[:, start:stop]
        y_group = ys[:, start:stop]
        cov_x = (x_group.T @ x_group) / max(1, n_samples - 1)
        cov_y = (y_group.T @ y_group) / max(1, n_samples - 1)
        cov_loss_x += off_diagonal(cov_x).pow(2).sum().div(group_features)
        cov_loss_y += off_diagonal(cov_y).pow(2).sum().div(group_features)

    cov_loss_x = cov_loss_x / num_groups
    cov_loss_y = cov_loss_y / num_groups
    cov_loss = scale * (cov_loss_x + cov_loss_y)
    total = (
        sim_coeff * repr_loss
        + std_coeff * std_loss
        + cov_coeff * cov_loss
    )
    return (
        total,
        repr_loss,
        std_loss,
        cov_loss,
        std_loss_x,
        std_loss_y,
        cov_loss_x,
        cov_loss_y,
    )


def reference_vicreg_loss_3d(
    x,
    y,
    sim_coeff,
    std_coeff,
    cov_coeff,
    n_chunks=10,
    num_groups=1,
    fp32_stats=False,
    zscore_for_cov=False,
    adaptive_cov_scale=False,
):
    x = x.permute(0, 2, 3, 4, 1).reshape(-1, x.shape[1])
    y = y.permute(0, 2, 3, 4, 1).reshape(-1, y.shape[1])
    shuffle = torch.randperm(x.shape[0], device=x.device)
    x_chunks = x[shuffle].chunk(max(1, int(n_chunks)), dim=0)
    y_chunks = y[shuffle].chunk(max(1, int(n_chunks)), dim=0)
    keys = (
        "loss",
        "repr_loss",
        "std_loss",
        "cov_loss",
        "std_loss_x",
        "std_loss_y",
        "cov_loss_x",
        "cov_loss_y",
    )
    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        values = reference_vicreg_loss(
            x_chunk,
            y_chunk,
            sim_coeff,
            std_coeff,
            cov_coeff,
            num_groups=num_groups,
            fp32_stats=fp32_stats,
            zscore_for_cov=zscore_for_cov,
            adaptive_cov_scale=adaptive_cov_scale,
        )
        for key, value in zip(keys, values):
            losses[key].append(value)
    return {key: torch.stack(values).mean() for key, values in losses.items()}
