"""Corrected sliced isotropic-Gaussian regularization for JEPA embeddings."""

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F
from torch import nn


class SIGRegLoss(nn.Module):
    """Match latent-channel distributions to an isotropic standard Gaussian.

    Spatial-temporal sites are samples and channels are features, giving an
    ``(B*T*H*W, C)`` matrix for each branch. Projection directions are shared
    by the prediction and target branches, resampled once per forward call,
    and generated from checkpointable step state.
    """

    def __init__(
        self,
        sim_coeff=1.0,
        sigreg_coeff=1.0,
        num_slices=1024,
        t_min=-4.0,
        t_max=4.0,
        t_points=17,
        slice_chunk_size=64,
        base_seed=0,
    ):
        super().__init__()
        if int(num_slices) <= 0:
            raise ValueError(f"num_slices must be positive, got {num_slices!r}")
        if int(t_points) < 2:
            raise ValueError(f"t_points must be at least 2, got {t_points!r}")
        if float(t_min) >= float(t_max):
            raise ValueError("t_min must be smaller than t_max")
        if int(slice_chunk_size) <= 0:
            raise ValueError(
                f"slice_chunk_size must be positive, got {slice_chunk_size!r}"
            )

        self.sim_coeff = float(sim_coeff)
        self.sigreg_coeff = float(sigreg_coeff)
        self.num_slices = int(num_slices)
        self.slice_chunk_size = int(slice_chunk_size)
        self.base_seed = int(base_seed)

        self.register_buffer(
            "t_grid",
            torch.linspace(float(t_min), float(t_max), int(t_points)),
        )
        self.register_buffer("projection_step", torch.zeros((), dtype=torch.long))

    @staticmethod
    def flatten_sites(embedding):
        """Convert ``(B, C, T, H, W)`` into ``(B*T*H*W, C)``."""

        if embedding.ndim != 5:
            raise ValueError(
                "SIGReg expects (B, C, T, H, W), "
                f"received shape {tuple(embedding.shape)}"
            )
        return embedding.permute(0, 2, 3, 4, 1).reshape(
            -1, embedding.shape[1]
        )

    def sample_directions(self, n_features, device):
        """Sample unit directions deterministically from advancing step state."""

        # Generate on CPU so the deterministic projection stream is identical
        # on CUDA, Apple MPS, and CPU (MPS has no device Generator support).
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.base_seed + int(self.projection_step.item()))
        directions = torch.randn(
            n_features,
            self.num_slices,
            dtype=torch.float32,
            generator=generator,
        ).to(device)
        directions = F.normalize(directions, p=2, dim=0)
        return directions

    @staticmethod
    def _global_mean(local_sum, local_count):
        """Differentiably aggregate a statistic over all distributed ranks."""

        if not (dist.is_available() and dist.is_initialized()):
            return local_sum / local_count

        global_sum = dist_nn.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        count = local_sum.new_tensor(float(local_count))
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        return global_sum / count

    def epps_pulley(self, samples, directions):
        """Return the mean sliced Epps–Pulley discrepancy for ``N x D`` data."""

        if samples.ndim != 2:
            raise ValueError(f"samples must be N x D, got {tuple(samples.shape)}")
        if samples.shape[0] < 1:
            raise ValueError("SIGReg requires at least one sample")
        if directions.shape[0] != samples.shape[1]:
            raise ValueError(
                "direction feature dimension does not match samples: "
                f"{directions.shape[0]} != {samples.shape[1]}"
            )

        samples = samples.float()
        directions = directions.float()
        t_grid = self.t_grid.float()
        target_cf = torch.exp(-0.5 * t_grid.square())
        integration_weight = target_cf / torch.sqrt(
            t_grid.new_tensor(2.0 * torch.pi)
        )
        discrepancies = []

        for direction_chunk in directions.split(self.slice_chunk_size, dim=1):
            projected = samples @ direction_chunk
            angles = projected.unsqueeze(-1) * t_grid
            real_sum = torch.cos(angles).sum(dim=0)
            imag_sum = torch.sin(angles).sum(dim=0)
            real = self._global_mean(real_sum, samples.shape[0])
            imag = self._global_mean(imag_sum, samples.shape[0])
            error = integration_weight * (
                (real - target_cf).square() + imag.square()
            )
            discrepancies.append(torch.trapz(error, t_grid, dim=1))

        return torch.cat(discrepancies).mean()

    def distribution_loss(self, samples, directions=None):
        """Evaluate one sample matrix, primarily for diagnostics and tests."""

        if directions is None:
            directions = self.sample_directions(samples.shape[1], samples.device)
        return self.epps_pulley(samples, directions)

    def two_branch_distribution_loss(self, prediction_samples, target_samples):
        """Regularize two ``N x D`` branches using shared random directions."""

        if prediction_samples.ndim != 2 or target_samples.ndim != 2:
            raise ValueError("SIGReg branches must both be N x D matrices")
        if prediction_samples.shape[1] != target_samples.shape[1]:
            raise ValueError("prediction and target feature dimensions must match")

        directions = self.sample_directions(
            prediction_samples.shape[1], prediction_samples.device
        )
        prediction_sigreg = self.epps_pulley(prediction_samples, directions)
        target_sigreg = self.epps_pulley(target_samples, directions)
        sigreg_loss = (prediction_sigreg + target_sigreg) / 2
        # Validation must not alter the projection stream used by later
        # optimizer steps; otherwise validation cadence changes training.
        if self.training:
            self.projection_step.add_(1)
        return sigreg_loss, prediction_sigreg, target_sigreg

    def forward(self, prediction, target, context=None):
        prediction_loss = F.mse_loss(prediction, target)
        prediction_samples = self.flatten_sites(prediction)
        target_samples = self.flatten_sites(target)

        sigreg_loss, prediction_sigreg, target_sigreg = (
            self.two_branch_distribution_loss(
                prediction_samples,
                target_samples,
            )
        )

        return {
            "loss": (
                self.sim_coeff * prediction_loss
                + self.sigreg_coeff * sigreg_loss
            ),
            "repr_loss": prediction_loss,
            "sigreg_loss": sigreg_loss,
            "sigreg_prediction_loss": prediction_sigreg,
            "sigreg_target_loss": target_sigreg,
        }
