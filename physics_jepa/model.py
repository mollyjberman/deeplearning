import torch

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ConvDecoder
from physics_jepa.losses import (
    BCS,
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
):
    encoder = ConvEncoder(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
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
    )
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder
