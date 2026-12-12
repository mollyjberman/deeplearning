"""Central construction of JEPA training losses."""

from .common import PredictionOnlyLoss
from .hierarchical import HierarchicalSIGRegLoss
from .legacy_sigreg import LegacySIGRegLoss
from .sigreg import SIGRegLoss
from .vicreg import VICRegLoss
from .research_variants import (
    DifferenceInnovationLoss,
    FlowAlignedLocalLoss,
    SlowFastSVRegLoss,
)


SUPPORTED_LOSSES = (
    "none",
    "vicreg",
    "legacy_sigreg",
    "sigreg",
    "hierarchical_sigreg",
    "hierarchical_hybrid",
    "hierarchical_site_vicreg",
    "slow_fast_svreg",
    "flow_aligned",
    "difference_innovation",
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
    global_coeff=0.0,
    local_coeff=0.0,
    dynamic_coeff=0.0,
    dynamic_type="variance",
    num_local_samples=1024,
    num_dynamic_samples=1024,
    dynamic_variance_gamma=1.0,
    sigreg_eps=1e-4,
    svreg_coeff=1.0,
    slow_coeff=1.0,
    fast_coeff=1.0,
    slow_fraction=0.25,
    flow_coeff=1.0,
    flow_scale=1.0,
    velocity_start_channel=1,
    innovation_coeff=1.0,
    site_vicreg_coeff=0.0,
    site_vicreg_scope="prediction_target",
    site_vicreg_ramp_steps=0,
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
    if name in {"hierarchical_sigreg", "hierarchical_hybrid", "hierarchical_site_vicreg"}:
        return HierarchicalSIGRegLoss(
            sim_coeff=sim_coeff,
            global_coeff=global_coeff,
            local_coeff=local_coeff,
            dynamic_coeff=dynamic_coeff,
            dynamic_type=dynamic_type,
            global_type=("vicreg" if name == "hierarchical_hybrid" else "sigreg"),
            global_std_coeff=std_coeff,
            global_cov_coeff=cov_coeff,
            num_slices=num_slices,
            num_local_samples=num_local_samples,
            num_dynamic_samples=num_dynamic_samples,
            t_min=sigreg_t_min,
            t_max=sigreg_t_max,
            t_points=sigreg_t_points,
            slice_chunk_size=sigreg_slice_chunk_size,
            variance_gamma=dynamic_variance_gamma,
            eps=sigreg_eps,
            base_seed=sigreg_seed,
            site_vicreg_coeff=(
                site_vicreg_coeff if name == "hierarchical_site_vicreg" else 0.0
            ),
            site_vicreg_std_coeff=std_coeff,
            site_vicreg_cov_coeff=cov_coeff,
            site_vicreg_scope=site_vicreg_scope,
            site_vicreg_ramp_steps=site_vicreg_ramp_steps,
        )
    if name == "slow_fast_svreg":
        return SlowFastSVRegLoss(
            sim_coeff=sim_coeff,
            svreg_coeff=svreg_coeff,
            slow_coeff=slow_coeff,
            fast_coeff=fast_coeff,
            slow_fraction=slow_fraction,
            num_slices=num_slices,
            variance_gamma=dynamic_variance_gamma,
            eps=sigreg_eps,
            base_seed=sigreg_seed,
        )
    if name == "flow_aligned":
        return FlowAlignedLocalLoss(
            sim_coeff=sim_coeff,
            flow_coeff=flow_coeff,
            svreg_coeff=svreg_coeff,
            velocity_start_channel=velocity_start_channel,
            flow_scale=flow_scale,
            num_slices=num_slices,
            variance_gamma=dynamic_variance_gamma,
            eps=sigreg_eps,
            base_seed=sigreg_seed,
        )
    if name == "difference_innovation":
        return DifferenceInnovationLoss(
            sim_coeff=sim_coeff,
            innovation_coeff=innovation_coeff,
            svreg_coeff=svreg_coeff,
            num_slices=num_slices,
            variance_gamma=dynamic_variance_gamma,
            eps=sigreg_eps,
            base_seed=sigreg_seed,
        )

    choices = ", ".join(SUPPORTED_LOSSES)
    raise ValueError(f"Unknown JEPA loss {name!r}. Supported losses: {choices}")
