import torch

from physics_jepa.utils.model_utils import (
    ConvDecoder,
    ConvEncoder,
    ConvPredictor,
    DualHeadConvEncoder,
    TrajectoryCode,
)
from physics_jepa.losses import (
    BCS,
    DualHeadJEPALoss,
    TrajectoryCodeLoss,
    build_jepa_loss,
    vicreg_loss,
    vicreg_loss_3d,
    vicreg_loss_bcs,
)

def get_model_and_loss_cnn(
    dims,
    num_res_blocks,
    num_frames,
    in_chans=2,
    sim_coeff=25,
    std_coeff=25,
    cov_coeff=1,
    bcs_coeff=1,
    num_slices=1024,
    loss_name="vicreg",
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
    dual_head_dim=64,
    trajectory_code_dim=32,
    trajectory_group_size=4,
    site_vicreg_coeff=0.0,
    site_vicreg_scope="prediction_target",
    site_vicreg_ramp_steps=0,
):
    encoder_class = DualHeadConvEncoder if loss_name == "dual_head" else ConvEncoder
    encoder_kwargs = dict(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
    if encoder_class is DualHeadConvEncoder:
        encoder_kwargs["head_dim"] = dual_head_dim
    encoder = encoder_class(**encoder_kwargs)
    if str(loss_name).startswith("trajectory_code_"):
        mode = str(loss_name).removeprefix("trajectory_code_")
        encoder.trajectory_code = TrajectoryCode(
            encoder.dims[-1], code_dim=trajectory_code_dim,
            group_size=trajectory_group_size, mode=mode,
        )
        loss = TrajectoryCodeLoss(
            sim_coeff=sim_coeff, code_coeff=bcs_coeff,
            std_coeff=std_coeff, cov_coeff=cov_coeff,
        )
    elif loss_name == "dual_head":
        loss = DualHeadJEPALoss(
            sim_coeff=sim_coeff,
            global_coeff=global_coeff,
            dynamic_coeff=dynamic_coeff,
            std_coeff=std_coeff,
            cov_coeff=cov_coeff,
            dynamic_type=dynamic_type,
            num_slices=num_slices,
            num_dynamic_samples=num_dynamic_samples,
            variance_gamma=dynamic_variance_gamma,
            eps=sigreg_eps,
            base_seed=sigreg_seed,
            t_min=sigreg_t_min,
            t_max=sigreg_t_max,
            t_points=sigreg_t_points,
            slice_chunk_size=sigreg_slice_chunk_size,
        )
    else:
        loss = build_jepa_loss(
        loss_name,
        sim_coeff=sim_coeff,
        std_coeff=std_coeff,
        cov_coeff=cov_coeff,
        bcs_coeff=bcs_coeff,
        num_slices=num_slices,
        sigreg_t_min=sigreg_t_min,
        sigreg_t_max=sigreg_t_max,
        sigreg_t_points=sigreg_t_points,
        sigreg_slice_chunk_size=sigreg_slice_chunk_size,
        sigreg_seed=sigreg_seed,
        global_coeff=global_coeff,
        local_coeff=local_coeff,
        dynamic_coeff=dynamic_coeff,
        dynamic_type=dynamic_type,
        num_local_samples=num_local_samples,
        num_dynamic_samples=num_dynamic_samples,
        dynamic_variance_gamma=dynamic_variance_gamma,
        sigreg_eps=sigreg_eps,
        svreg_coeff=svreg_coeff,
        slow_coeff=slow_coeff,
        fast_coeff=fast_coeff,
        slow_fraction=slow_fraction,
        flow_coeff=flow_coeff,
        flow_scale=flow_scale,
        velocity_start_channel=velocity_start_channel,
            innovation_coeff=innovation_coeff,
            site_vicreg_coeff=site_vicreg_coeff,
            site_vicreg_scope=site_vicreg_scope,
            site_vicreg_ramp_steps=site_vicreg_ramp_steps,
        )
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder
