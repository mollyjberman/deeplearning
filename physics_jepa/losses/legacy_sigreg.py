"""The supplied BCS/SIGReg behavior, preserved for reproducibility."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class BCS(nn.Module):
    """Baseline Gaussian-matching module copied without algorithmic changes."""

    def __init__(self, num_slices=1024):
        super().__init__()
        if int(num_slices) <= 0:
            raise ValueError(f"num_slices must be positive, got {num_slices!r}")
        self.num_slices = int(num_slices)
        self.step = 0

    @staticmethod
    def epps_pulley(x):
        def all_reduce(value, op):
            if dist.is_available() and dist.is_initialized():
                op = dist.nn.ReduceOp.__dict__[op]
                dist.nn.all_reduce(value, op=op)
                return value
            return value

        t = torch.linspace(-4, 4, 17, device=x.device)
        exp_f = torch.exp(-0.5 * t**2)
        x_t = x.unsqueeze(2) * t
        ecf = (1j * x_t).exp().mean(0)
        ecf = all_reduce(ecf, op="AVG")
        err = exp_f * (ecf - exp_f).abs() ** 2
        return torch.trapz(err, t, dim=1)

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            device = views.device
            generator = torch.Generator(device=device)
            generator.manual_seed(self.step)
            projection_shape = (views.size(2), self.num_slices)
            directions = torch.randn(
                projection_shape,
                device=device,
                generator=generator,
            )
            directions /= directions.norm(p=2, dim=0)
        projected_views = views @ directions
        self.step += 1
        return sum(
            self.epps_pulley(view).mean() for view in projected_views
        ) / len(views)


def vicreg_loss_bcs(x, y, sim_coeff, bcs_coeff, num_slices=1024):
    """Exact legacy call pattern, including a fresh ``BCS`` per invocation."""

    bcs = BCS(num_slices=num_slices)

    x = x.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1)
    y = y.permute(0, 2, 3, 4, 1).reshape(y.shape[0], -1)

    sim_loss = F.mse_loss(x, y)
    bcs_loss = bcs(x, y)

    return {
        "loss": sim_coeff * sim_loss + bcs_coeff * bcs_loss,
        "sim_loss": sim_loss,
        "bcs_loss": bcs_loss,
    }


class LegacySIGRegLoss(nn.Module):
    """Module selector that intentionally retains the supplied legacy behavior."""

    def __init__(self, sim_coeff=1.0, bcs_coeff=1.0, num_slices=1024):
        super().__init__()
        if int(num_slices) <= 0:
            raise ValueError(f"num_slices must be positive, got {num_slices!r}")
        self.sim_coeff = float(sim_coeff)
        self.bcs_coeff = float(bcs_coeff)
        self.num_slices = int(num_slices)

    def forward(self, prediction, target, context=None):
        if (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            raise RuntimeError(
                "legacy_sigreg preserves a broken distributed aggregation path "
                "and is supported only on one process; use corrected sigreg for DDP"
            )
        return vicreg_loss_bcs(
            prediction,
            target,
            sim_coeff=self.sim_coeff,
            bcs_coeff=self.bcs_coeff,
            num_slices=self.num_slices,
        )
