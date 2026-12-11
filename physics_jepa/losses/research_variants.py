"""Experimental label-free objectives motivated by recent JEPA research."""

import torch
import torch.nn.functional as F
from torch import nn


class SlicedVarianceFloor(nn.Module):
    """Floor standard deviation along deterministic random latent directions."""

    def __init__(self, num_slices=64, gamma=1.0, eps=1e-4, base_seed=0):
        super().__init__()
        if int(num_slices) <= 0:
            raise ValueError("num_slices must be positive")
        if float(gamma) < 0 or float(eps) <= 0:
            raise ValueError("gamma must be nonnegative and eps positive")
        self.num_slices = int(num_slices)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.base_seed = int(base_seed)
        self.register_buffer("projection_step", torch.zeros((), dtype=torch.long))

    def _directions(self, n_features, device):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.base_seed + int(self.projection_step.item()))
        directions = torch.randn(
            n_features,
            self.num_slices,
            generator=generator,
            dtype=torch.float32,
        ).to(device)
        return F.normalize(directions, p=2, dim=0)

    def _loss(self, samples, directions):
        if samples.ndim != 2 or samples.shape[0] < 2:
            raise ValueError("sliced variance requires an N x D matrix with N >= 2")
        projected = samples.float() @ directions
        std = torch.sqrt(projected.var(dim=0, unbiased=False) + self.eps)
        return F.relu(self.gamma - std).square().mean()

    def forward(self, samples):
        directions = self._directions(samples.shape[1], samples.device)
        loss = self._loss(samples, directions)
        if self.training:
            self.projection_step.add_(1)
        return loss

    def two_branch_loss(self, first, second):
        if first.shape[1] != second.shape[1]:
            raise ValueError("sliced variance branches must share feature dimension")
        directions = self._directions(first.shape[1], first.device)
        loss = (self._loss(first, directions) + self._loss(second, directions)) / 2
        if self.training:
            self.projection_step.add_(1)
        return loss


def flatten_sites(embedding):
    if embedding.ndim != 5:
        raise ValueError("embedding must have shape B x C x T x H x W")
    return embedding.permute(0, 2, 3, 4, 1).reshape(-1, embedding.shape[1])


class SlowFastSVRegLoss(nn.Module):
    """Reserve channels for persistent content and changing innovations."""

    def __init__(
        self,
        sim_coeff=1.0,
        svreg_coeff=1.0,
        slow_coeff=1.0,
        fast_coeff=1.0,
        slow_fraction=0.25,
        num_slices=64,
        variance_gamma=1.0,
        eps=1e-4,
        base_seed=0,
    ):
        super().__init__()
        if not 0 < float(slow_fraction) < 1:
            raise ValueError("slow_fraction must lie strictly between zero and one")
        self.sim_coeff = float(sim_coeff)
        self.svreg_coeff = float(svreg_coeff)
        self.slow_coeff = float(slow_coeff)
        self.fast_coeff = float(fast_coeff)
        self.slow_fraction = float(slow_fraction)
        self.variance_gamma = float(variance_gamma)
        self.eps = float(eps)
        self.svreg = SlicedVarianceFloor(
            num_slices=num_slices,
            gamma=variance_gamma,
            eps=eps,
            base_seed=base_seed,
        )

    def _split(self, embedding):
        n_slow = max(1, min(embedding.shape[1] - 1, round(
            embedding.shape[1] * self.slow_fraction
        )))
        return embedding[:, :n_slow], embedding[:, n_slow:]

    def _slow_loss(self, context, target):
        context_sites = flatten_sites(context)
        target_sites = flatten_sites(target)
        change = (target_sites - context_sites).square().mean()
        variance = torch.cat((context_sites, target_sites), dim=0).float().var(
            dim=0, unbiased=False
        ).mean()
        return change / (2 * variance + self.eps)

    def _fast_loss(self, prediction, target, context):
        losses = []
        for delta in (prediction - context, target - context):
            std = torch.sqrt(
                flatten_sites(delta).float().var(dim=0, unbiased=False) + self.eps
            )
            losses.append(F.relu(self.variance_gamma - std).square().mean())
        return (losses[0] + losses[1]) / 2

    def forward(self, prediction, target, context=None, **_):
        if context is None:
            raise ValueError("slow-fast loss requires context embeddings")
        prediction_loss = F.mse_loss(prediction, target)
        slow_context, fast_context = self._split(context)
        slow_target, fast_target = self._split(target)
        _, fast_prediction = self._split(prediction)
        slow_loss = self._slow_loss(slow_context, slow_target)
        fast_loss = self._fast_loss(fast_prediction, fast_target, fast_context)
        svreg_loss = self.svreg.two_branch_loss(
            flatten_sites(prediction), flatten_sites(target)
        )
        anticollapse = (
            self.svreg_coeff * svreg_loss
            + self.slow_coeff * slow_loss
            + self.fast_coeff * fast_loss
        )
        return {
            "loss": self.sim_coeff * prediction_loss + anticollapse,
            "repr_loss": prediction_loss,
            "anticollapse_loss": anticollapse,
            "svreg_loss": svreg_loss,
            "slow_loss": slow_loss,
            "fast_loss": fast_loss,
        }


class FlowAlignedLocalLoss(nn.Module):
    """Align local features after transport by observed velocity channels."""

    requires_raw_fields = True

    def __init__(
        self,
        sim_coeff=1.0,
        flow_coeff=1.0,
        svreg_coeff=1.0,
        velocity_start_channel=1,
        flow_scale=1.0,
        num_slices=64,
        variance_gamma=1.0,
        eps=1e-4,
        base_seed=0,
    ):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.flow_coeff = float(flow_coeff)
        self.svreg_coeff = float(svreg_coeff)
        self.velocity_start_channel = int(velocity_start_channel)
        self.flow_scale = float(flow_scale)
        self.svreg = SlicedVarianceFloor(
            num_slices=num_slices,
            gamma=variance_gamma,
            eps=eps,
            base_seed=base_seed,
        )

    def _warp_target(self, target, raw_context):
        if target.shape[2] != 1:
            raise ValueError("flow-aligned pilot expects a singleton latent time axis")
        start = self.velocity_start_channel
        if raw_context.ndim != 5 or raw_context.shape[1] < start + 2:
            raise ValueError("raw context does not contain two configured velocity channels")
        height, width = target.shape[-2:]
        velocity = raw_context[:, start : start + 2, -1].detach()
        velocity = F.interpolate(
            velocity, size=(height, width), mode="bilinear", align_corners=True
        )
        y = torch.linspace(-1, 1, height, device=target.device)
        x = torch.linspace(-1, 1, width, device=target.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1).expand(target.shape[0], -1, -1, -1).clone()
        if width > 1:
            grid[..., 0] += 2 * self.flow_scale * velocity[:, 0] / (width - 1)
        if height > 1:
            grid[..., 1] += 2 * self.flow_scale * velocity[:, 1] / (height - 1)
        warped = F.grid_sample(
            target[:, :, 0], grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return warped.unsqueeze(2)

    def forward(
        self,
        prediction,
        target,
        context=None,
        raw_context=None,
        **_,
    ):
        if context is None or raw_context is None:
            raise ValueError("flow-aligned loss requires latent and raw context")
        prediction_loss = F.mse_loss(prediction, target)
        warped_target = self._warp_target(target, raw_context)
        flow_loss = F.mse_loss(context, warped_target)
        svreg_loss = self.svreg.two_branch_loss(
            flatten_sites(prediction), flatten_sites(target)
        )
        anticollapse = self.flow_coeff * flow_loss + self.svreg_coeff * svreg_loss
        return {
            "loss": self.sim_coeff * prediction_loss + anticollapse,
            "repr_loss": prediction_loss,
            "anticollapse_loss": anticollapse,
            "flow_loss": flow_loss,
            "svreg_loss": svreg_loss,
        }


class DifferenceInnovationLoss(nn.Module):
    """Align predicted latent innovations with encoded raw field differences."""

    requires_difference_embedding = True

    def __init__(
        self,
        sim_coeff=1.0,
        innovation_coeff=1.0,
        svreg_coeff=1.0,
        num_slices=64,
        variance_gamma=1.0,
        eps=1e-4,
        base_seed=0,
    ):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.innovation_coeff = float(innovation_coeff)
        self.svreg_coeff = float(svreg_coeff)
        self.svreg = SlicedVarianceFloor(
            num_slices=num_slices,
            gamma=variance_gamma,
            eps=eps,
            base_seed=base_seed,
        )

    def forward(
        self,
        prediction,
        target,
        context=None,
        difference_embedding=None,
        **_,
    ):
        if context is None or difference_embedding is None:
            raise ValueError("innovation loss requires context and difference embeddings")
        prediction_loss = F.mse_loss(prediction, target)
        innovation = prediction - context
        difference_target = difference_embedding.detach()
        if (
            difference_target.ndim + 1 == innovation.ndim
            and innovation.shape[2] == 1
        ):
            difference_target = difference_target.unsqueeze(2)
        if difference_target.shape != innovation.shape:
            raise ValueError(
                "difference embedding shape does not match latent innovation: "
                f"{difference_target.shape} != {innovation.shape}"
            )
        innovation_loss = F.mse_loss(
            innovation,
            difference_target,
        )
        svreg_loss = self.svreg.two_branch_loss(
            flatten_sites(prediction), flatten_sites(target)
        )
        anticollapse = (
            self.innovation_coeff * innovation_loss
            + self.svreg_coeff * svreg_loss
        )
        return {
            "loss": self.sim_coeff * prediction_loss + anticollapse,
            "repr_loss": prediction_loss,
            "anticollapse_loss": anticollapse,
            "innovation_loss": innovation_loss,
            "svreg_loss": svreg_loss,
        }
