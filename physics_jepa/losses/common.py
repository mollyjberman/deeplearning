"""Common JEPA loss components."""

import torch
import torch.nn.functional as F
from torch import nn


class PredictionOnlyLoss(nn.Module):
    """JEPA prediction loss with no anti-collapse regularizer."""

    def __init__(self, sim_coeff: float = 1.0):
        super().__init__()
        self.sim_coeff = float(sim_coeff)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        context=None,
    ):
        prediction_loss = F.mse_loss(prediction, target)
        return {
            "loss": self.sim_coeff * prediction_loss,
            "repr_loss": prediction_loss,
        }
