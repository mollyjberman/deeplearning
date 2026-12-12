"""JEPA loss modules and their behavior-preserving baseline implementations."""

from .common import PredictionOnlyLoss
from .factory import SUPPORTED_LOSSES, build_jepa_loss
from .hierarchical import HierarchicalSIGRegLoss
from .dual_head import DualHeadJEPALoss
from .trajectory_code import TrajectoryCodeLoss
from .legacy_sigreg import BCS, LegacySIGRegLoss, vicreg_loss_bcs
from .sigreg import SIGRegLoss
from .research_variants import (
    DifferenceInnovationLoss,
    FlowAlignedLocalLoss,
    SlowFastSVRegLoss,
    SlicedVarianceFloor,
)
from .vicreg import VICRegLoss, vicreg_loss, vicreg_loss_3d

__all__ = [
    "BCS",
    "LegacySIGRegLoss",
    "HierarchicalSIGRegLoss",
    "DualHeadJEPALoss",
    "TrajectoryCodeLoss",
    "PredictionOnlyLoss",
    "SUPPORTED_LOSSES",
    "SIGRegLoss",
    "SlicedVarianceFloor",
    "SlowFastSVRegLoss",
    "FlowAlignedLocalLoss",
    "DifferenceInnovationLoss",
    "VICRegLoss",
    "build_jepa_loss",
    "vicreg_loss",
    "vicreg_loss_3d",
    "vicreg_loss_bcs",
]
