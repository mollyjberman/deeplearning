"""JEPA loss with label-free cross-window trajectory-code regularization."""

import torch.nn.functional as F
from torch import nn

from .vicreg import vicreg_loss


class TrajectoryCodeLoss(nn.Module):
    def __init__(self, sim_coeff=2.0, code_coeff=1.0, std_coeff=1.0, cov_coeff=1.0):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.code_coeff = float(code_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)

    def forward(self, prediction, target, *, code_view_a, code_view_b):
        prediction_loss = F.mse_loss(prediction, target)
        code_values = vicreg_loss(
            code_view_a,
            code_view_b,
            sim_coeff=1.0,
            std_coeff=self.std_coeff,
            cov_coeff=self.cov_coeff,
            num_groups=1,
            fp32_stats=True,
        )
        code_loss = code_values[0]
        return {
            "loss": self.sim_coeff * prediction_loss + self.code_coeff * code_loss,
            "prediction_loss": prediction_loss,
            "code_loss": code_loss,
            "code_std_loss": code_values[2],
            "code_cov_loss": code_values[3],
        }
