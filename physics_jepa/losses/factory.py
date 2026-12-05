"""Central construction of JEPA training losses."""

from .common import PredictionOnlyLoss
from .legacy_sigreg import LegacySIGRegLoss
from .vicreg import VICRegLoss


SUPPORTED_LOSSES = (
    "none",
    "vicreg",
    "legacy_sigreg",
)


def build_jepa_loss(
    name="vicreg",
    *,
    sim_coeff=25,
    std_coeff=25,
    cov_coeff=1,
    bcs_coeff=1,
    num_slices=1024,
):
    """Build one explicit, persistent JEPA loss module.

    ``gaussian_matching`` remains an alias for ``legacy_sigreg`` so historical
    command lines reproduce the supplied baseline.
    """

    if name is None:
        name = "vicreg"
    name = str(name).lower()

    if name == "none":
        return PredictionOnlyLoss(sim_coeff=sim_coeff)
    if name == "vicreg":
        return VICRegLoss(
            sim_coeff=sim_coeff,
            std_coeff=std_coeff,
            cov_coeff=cov_coeff,
            n_chunks=5,
            num_groups=1,
            fp32_stats=False,
        )
    if name in {"legacy_sigreg", "gaussian_matching"}:
        return LegacySIGRegLoss(
            sim_coeff=sim_coeff,
            bcs_coeff=bcs_coeff,
            num_slices=num_slices,
        )

    choices = ", ".join(SUPPORTED_LOSSES)
    raise ValueError(f"Unknown JEPA loss {name!r}. Supported losses: {choices}")
