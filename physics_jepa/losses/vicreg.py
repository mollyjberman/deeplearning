"""Behavior-preserving VICReg implementation from the project baseline."""

from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn


def vicreg_loss_3d(
    x, y, sim_coeff, std_coeff, cov_coeff, n_chunks=10,
    num_groups=1,
    fp32_stats=False,
    zscore_for_cov=False,
    adaptive_cov_scale=False,
):
    """Compute the baseline VICReg loss for ``(B, C, T, H, W)`` tensors."""

    # Flatten to (N, C) where N = B*T*H*W.
    x = x.permute(0, 2, 3, 4, 1).reshape(-1, x.shape[1])
    y = y.permute(0, 2, 3, 4, 1).reshape(-1, y.shape[1])

    n_samples = x.shape[0]

    # Shuffle rows to decorrelate neighborhoods, then chunk.
    shuffle_idx = torch.randperm(n_samples, device=x.device)
    x_shuffled = x[shuffle_idx]
    y_shuffled = y[shuffle_idx]

    n_chunks = max(1, int(n_chunks))
    x_chunks = x_shuffled.chunk(n_chunks, dim=0)
    y_chunks = y_shuffled.chunk(n_chunks, dim=0)

    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        out = vicreg_loss(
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
        (
            loss,
            repr_loss,
            std_loss,
            cov_loss,
            std_loss_x,
            std_loss_y,
            cov_loss_x,
            cov_loss_y,
        ) = out

        losses["loss"].append(loss)
        losses["repr_loss"].append(repr_loss)
        losses["std_loss"].append(std_loss)
        losses["cov_loss"].append(cov_loss)
        losses["std_loss_x"].append(std_loss_x)
        losses["std_loss_y"].append(std_loss_y)
        losses["cov_loss_x"].append(cov_loss_x)
        losses["cov_loss_y"].append(cov_loss_y)

    return {key: torch.stack(values).mean() for key, values in losses.items()}


def vicreg_loss(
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
    """Baseline group-wise VICReg for two ``(N, C)`` matrices."""

    n_samples, n_features = x.shape
    assert n_features % num_groups == 0, (
        f"C={n_features} must be divisible by num_groups={num_groups}"
    )
    features_per_group = n_features // num_groups

    def off_diagonal(matrix):
        rows, columns = matrix.shape
        assert rows == columns
        return matrix.flatten()[:-1].view(rows - 1, rows + 1)[:, 1:].flatten()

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
        scale_x = std_x.detach().clamp_min(1e-3)
        scale_y = std_y.detach().clamp_min(1e-3)
        xs = xs / scale_x
        ys = ys / scale_y

    cov_loss_x = xs.new_tensor(0.0)
    cov_loss_y = ys.new_tensor(0.0)

    if adaptive_cov_scale:
        scale = min(1.0, float(n_samples) / float(8 * features_per_group))
    else:
        scale = 1.0

    for group in range(num_groups):
        start = group * features_per_group
        stop = (group + 1) * features_per_group
        x_group = xs[:, start:stop]
        y_group = ys[:, start:stop]

        cov_x = (x_group.T @ x_group) / max(1, (n_samples - 1))
        cov_y = (y_group.T @ y_group) / max(1, (n_samples - 1))

        cov_loss_x = (
            cov_loss_x
            + off_diagonal(cov_x).pow_(2).sum().div(features_per_group)
        )
        cov_loss_y = (
            cov_loss_y
            + off_diagonal(cov_y).pow_(2).sum().div(features_per_group)
        )

    cov_loss_x = cov_loss_x / num_groups
    cov_loss_y = cov_loss_y / num_groups
    cov_loss = scale * (cov_loss_x + cov_loss_y)

    total_loss = (
        sim_coeff * repr_loss
        + std_coeff * std_loss
        + cov_coeff * cov_loss
    )

    return (
        total_loss,
        repr_loss,
        std_loss,
        cov_loss,
        std_loss_x,
        std_loss_y,
        cov_loss_x,
        cov_loss_y,
    )


class VICRegLoss(nn.Module):
    """Module wrapper around the exact baseline 3D VICReg path."""

    def __init__(
        self,
        sim_coeff=25,
        std_coeff=25,
        cov_coeff=1,
        n_chunks=5,
        num_groups=1,
        fp32_stats=False,
        zscore_for_cov=False,
        adaptive_cov_scale=False,
    ):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.n_chunks = int(n_chunks)
        self.num_groups = int(num_groups)
        self.fp32_stats = bool(fp32_stats)
        self.zscore_for_cov = bool(zscore_for_cov)
        self.adaptive_cov_scale = bool(adaptive_cov_scale)

    def forward(self, prediction, target, context=None):
        return vicreg_loss_3d(
            prediction,
            target,
            sim_coeff=self.sim_coeff,
            std_coeff=self.std_coeff,
            cov_coeff=self.cov_coeff,
            n_chunks=self.n_chunks,
            num_groups=self.num_groups,
            fp32_stats=self.fp32_stats,
            zscore_for_cov=self.zscore_for_cov,
            adaptive_cov_scale=self.adaptive_cov_scale,
        )
