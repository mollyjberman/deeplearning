"""Label-free offline diagnostics for JEPA representations.

All public statistics use float64 on CPU. This module deliberately accepts
embeddings only: physical labels belong exclusively to downstream scoring.
"""

import math

import numpy as np
import torch


def _matrix(values, name="embeddings"):
    values = torch.as_tensor(values).detach().to(device="cpu", dtype=torch.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} must be N x D, got {tuple(values.shape)}")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"{name} must be nonempty")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


class CovarianceAccumulator:
    """Accumulate a centered ``D x D`` covariance without storing all rows."""

    def __init__(self):
        self.count = 0
        self.sum_x = None
        self.sum_xx = None

    def update(self, batch):
        batch = _matrix(batch, "batch")
        if self.sum_x is None:
            self.sum_x = torch.zeros(batch.shape[1], dtype=torch.float64)
            self.sum_xx = torch.zeros(
                batch.shape[1], batch.shape[1], dtype=torch.float64
            )
        if batch.shape[1] != self.sum_x.shape[0]:
            raise ValueError("all batches must have the same feature dimension")
        self.count += batch.shape[0]
        self.sum_x += batch.sum(dim=0)
        self.sum_xx += batch.T @ batch
        return self

    def mean(self):
        if self.count == 0:
            raise ValueError("cannot summarize an empty accumulator")
        return self.sum_x / self.count

    def scatter(self):
        mean = self.mean()
        result = self.sum_xx - self.count * torch.outer(mean, mean)
        return (result + result.T) / 2

    def uncentered_scatter(self):
        if self.count == 0:
            raise ValueError("cannot summarize an empty accumulator")
        return (self.sum_xx + self.sum_xx.T) / 2

    def covariance(self):
        if self.count < 2:
            return torch.zeros_like(self.sum_xx)
        return self.scatter() / (self.count - 1)


def coordinate_mean(values):
    return _matrix(values).mean(dim=0)


def coordinate_std(values):
    values = _matrix(values)
    return values.std(dim=0, unbiased=values.shape[0] > 1)


def covariance_matrix(values):
    return CovarianceAccumulator().update(values).covariance()


def covariance_offdiag_ratio(values, eps=1e-12):
    covariance = covariance_matrix(values)
    offdiag = covariance - torch.diag_embed(torch.diagonal(covariance))
    return offdiag.norm() / covariance.norm().clamp_min(float(eps))


def singular_values(values, *, center=False):
    """Return raw or centered matrix singular values in descending order."""

    accumulator = CovarianceAccumulator().update(values)
    gram = accumulator.scatter() if center else accumulator.uncentered_scatter()
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0)
    return eigenvalues.sqrt().flip(0)


def numerical_rank(values, rtol=1e-6, atol=0.0):
    spectrum = singular_values(values)
    threshold = max(float(atol), float(rtol) * float(spectrum.max()))
    return int((spectrum > threshold).sum().item())


def effective_rank_rankme(values, eps=1e-12):
    spectrum = singular_values(values)
    probabilities = spectrum / spectrum.sum().clamp_min(float(eps))
    entropy = -(probabilities * probabilities.clamp_min(float(eps)).log()).sum()
    return entropy.exp()


def participation_ratio(values, eps=1e-12):
    """Effective covariance rank, ``(sum lambda)^2 / sum lambda^2``."""

    spectrum = singular_values(values, center=True)
    eigenvalues = spectrum.square()
    return eigenvalues.sum().square() / eigenvalues.square().sum().clamp_min(
        float(eps)
    )


def stable_condition_number(values, rtol=1e-6, eps=1e-12):
    spectrum = singular_values(values)
    stable = spectrum[spectrum > spectrum.max() * float(rtol)]
    if stable.numel() == 0:
        return torch.tensor(math.inf, dtype=torch.float64)
    return spectrum.max() / stable.min().clamp_min(float(eps))


def heldout_epps_pulley(
    values,
    *,
    num_slices=256,
    seed=1_000_003,
    t_min=-4.0,
    t_max=4.0,
    t_points=33,
    slice_chunk_size=64,
):
    """Sliced Gaussian discrepancy using a fixed, held-out projection set."""

    values = _matrix(values)
    if int(num_slices) <= 0 or int(slice_chunk_size) <= 0:
        raise ValueError("num_slices and slice_chunk_size must be positive")
    if int(t_points) < 2 or float(t_min) >= float(t_max):
        raise ValueError("the diagnostic t grid must be increasing with >=2 points")
    generator = torch.Generator().manual_seed(int(seed))
    directions = torch.randn(
        values.shape[1], int(num_slices), generator=generator, dtype=torch.float64
    )
    directions /= directions.norm(dim=0, keepdim=True).clamp_min(1e-12)
    grid = torch.linspace(float(t_min), float(t_max), int(t_points), dtype=torch.float64)
    target = torch.exp(-0.5 * grid.square())
    weight = target / torch.sqrt(grid.new_tensor(2.0 * torch.pi))
    scores = []
    for chunk in directions.split(int(slice_chunk_size), dim=1):
        angles = (values @ chunk).unsqueeze(-1) * grid
        real = torch.cos(angles).mean(dim=0)
        imaginary = torch.sin(angles).mean(dim=0)
        error = weight * ((real - target).square() + imaginary.square())
        scores.append(torch.trapz(error, grid, dim=1))
    return torch.cat(scores).mean()


def temporal_differences(latents):
    """Flatten adjacent differences from ``(B, C, T, H, W)`` to ``(N, C)``."""

    latents = torch.as_tensor(latents).detach().to(device="cpu", dtype=torch.float64)
    if latents.ndim != 5:
        raise ValueError(f"latents must be B x C x T x H x W, got {latents.shape}")
    if latents.shape[2] < 2:
        raise ValueError("temporal diagnostics require at least two latent frames")
    differences = latents[:, :, 1:] - latents[:, :, :-1]
    return differences.permute(0, 2, 3, 4, 1).reshape(-1, latents.shape[1])


def transition_differences(context, target):
    """Flatten context-to-target changes when final latent time has length one."""

    context = torch.as_tensor(context)
    target = torch.as_tensor(target)
    if context.shape != target.shape or context.ndim != 5:
        raise ValueError("context and target must share a B x C x T x H x W shape")
    changes = target - context
    return changes.permute(0, 2, 3, 4, 1).reshape(-1, changes.shape[1]).double()


def prediction_mse(prediction, target):
    prediction = torch.as_tensor(prediction).double()
    target = torch.as_tensor(target).double()
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    return (prediction - target).square().mean()


def summarize_embeddings(values, *, epps_pulley_seed=1_000_003, num_slices=256):
    """Return scalar, JSON-ready diagnostics plus coordinate/spectral vectors."""

    values = _matrix(values)
    means = coordinate_mean(values)
    stds = coordinate_std(values)
    covariance = covariance_matrix(values)
    spectrum = singular_values(values)
    covariance_spectrum = singular_values(values, center=True)
    norms = values.norm(dim=1)
    return {
        "num_samples": int(values.shape[0]),
        "num_features": int(values.shape[1]),
        "coordinate_mean": means.tolist(),
        "coordinate_std": stds.tolist(),
        "coordinate_std_min": float(stds.min()),
        "coordinate_std_mean": float(stds.mean()),
        "covariance_trace": float(torch.trace(covariance)),
        "covariance_offdiag_frobenius": float(
            (covariance - torch.diag_embed(torch.diagonal(covariance))).norm()
        ),
        "covariance_offdiag_ratio": float(covariance_offdiag_ratio(values)),
        "singular_values": spectrum.tolist(),
        "covariance_singular_values": covariance_spectrum.tolist(),
        "numerical_rank": numerical_rank(values),
        "effective_rank_rankme": float(effective_rank_rankme(values)),
        "participation_ratio": float(participation_ratio(values)),
        "stable_condition_number": float(stable_condition_number(values)),
        "heldout_epps_pulley": float(
            heldout_epps_pulley(
                values, num_slices=num_slices, seed=epps_pulley_seed
            )
        ),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std(unbiased=norms.numel() > 1)),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
    }


def summarize_temporal(latents, **kwargs):
    return summarize_embeddings(temporal_differences(latents), **kwargs)


def to_records(summary, *, method, seed, split, checkpoint, step):
    """Convert a summary into tidy scalar/vector-indexed result records."""

    records = []
    metadata = {
        "method": str(method),
        "seed": int(seed),
        "split": str(split),
        "checkpoint": str(checkpoint),
        "step": int(step),
    }
    for metric, value in summary.items():
        values = value if isinstance(value, list) else [value]
        for index, item in enumerate(values):
            name = f"{metric}_{index:04d}" if isinstance(value, list) else metric
            records.append({**metadata, "metric": name, "value": item})
    return records


def load_embedding_array(path, key):
    """Load one embedding matrix from an NPZ without reading any label arrays."""

    with np.load(path, allow_pickle=False) as artifact:
        if key not in artifact:
            raise KeyError(f"{key!r} is not present in {path}")
        return np.asarray(artifact[key])
