"""Loss routing for separate global-VICReg and dynamic-hierarchical heads."""

import torch.nn.functional as F
from torch import nn

from .hierarchical import HierarchicalSIGRegLoss
from .vicreg import vicreg_loss


class DualHeadJEPALoss(nn.Module):
    def __init__(
        self,
        *,
        sim_coeff=2.0,
        global_coeff=1.0,
        dynamic_coeff=1.0,
        std_coeff=40.0,
        cov_coeff=2.0,
        dynamic_type="variance",
        num_slices=64,
        num_dynamic_samples=256,
        variance_gamma=1.0,
        eps=1e-4,
        base_seed=0,
        t_min=-4.0,
        t_max=4.0,
        t_points=17,
        slice_chunk_size=64,
    ):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.global_coeff = float(global_coeff)
        self.dynamic_coeff = float(dynamic_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.dynamic_loss = HierarchicalSIGRegLoss(
            sim_coeff=0.0,
            global_coeff=0.0,
            local_coeff=0.0,
            dynamic_coeff=1.0,
            dynamic_type=dynamic_type,
            num_slices=num_slices,
            num_dynamic_samples=num_dynamic_samples,
            variance_gamma=variance_gamma,
            eps=eps,
            base_seed=base_seed,
            t_min=t_min,
            t_max=t_max,
            t_points=t_points,
            slice_chunk_size=slice_chunk_size,
        )

    @staticmethod
    def _pool(values):
        return values.mean(dim=tuple(range(2, values.ndim)))

    def forward(
        self,
        prediction,
        target,
        context,
        *,
        global_prediction,
        global_target,
        dynamic_prediction,
        dynamic_target,
        dynamic_context,
    ):
        prediction_loss = F.mse_loss(prediction, target)
        global_values = vicreg_loss(
            self._pool(global_prediction),
            self._pool(global_target),
            sim_coeff=0.0,
            std_coeff=self.std_coeff,
            cov_coeff=self.cov_coeff,
            num_groups=1,
            fp32_stats=True,
        )
        dynamic_values = self.dynamic_loss(
            dynamic_prediction.unsqueeze(2),
            dynamic_target.unsqueeze(2),
            context=dynamic_context.unsqueeze(2),
        )
        global_loss = global_values[0]
        dynamic_loss = dynamic_values["dynamic_loss"]
        loss = (
            self.sim_coeff * prediction_loss
            + self.global_coeff * global_loss
            + self.dynamic_coeff * dynamic_loss
        )
        return {
            "loss": loss,
            "prediction_loss": prediction_loss,
            "global_loss": global_loss,
            "global_std_loss": global_values[2],
            "global_cov_loss": global_values[3],
            "dynamic_loss": dynamic_loss,
        }
