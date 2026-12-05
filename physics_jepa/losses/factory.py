"""Central construction of JEPA training losses."""

from .common import PredictionOnlyLoss
from .legacy_sigreg import LegacySIGRegLoss
from .sigreg import SIGRegLoss
from .vicreg import VICRegLoss


SUPPORTED_LOSSES = (
    "none",
    "vicreg",
    "legacy_sigreg",
    "sigreg",
)


def build_jepa_loss(
    name="vicreg",
    *,
    sim_coeff=25,
    std_coeff=25,
    cov_coeff=1,
    bcs_coeff=1,
    num_slices=1024,
    sigreg_t_min=-4.0,
    sigreg_t_max=4.0,
    sigreg_t_points=17,
    sigreg_slice_chunk_size=64,
    sigreg_seed=0,
):
    """Build one explicit JEPA loss wrapper.

    ``gaussian_matching`` remains an alias for ``legacy_sigreg`` so historical
    command lines reproduce the supplied baseline. Corrected ``sigreg`` owns
    persistent projection-step state; the legacy wrapper intentionally does
    not preserve its internal BCS object.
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
    if name == "sigreg":
        return SIGRegLoss(
            sim_coeff=sim_coeff,
            sigreg_coeff=bcs_coeff,
            num_slices=num_slices,
            t_min=sigreg_t_min,
            t_max=sigreg_t_max,
            t_points=sigreg_t_points,
            slice_chunk_size=sigreg_slice_chunk_size,
            base_seed=sigreg_seed,
        )

    choices = ", ".join(SUPPORTED_LOSSES)
    raise ValueError(f"Unknown JEPA loss {name!r}. Supported losses: {choices}")
