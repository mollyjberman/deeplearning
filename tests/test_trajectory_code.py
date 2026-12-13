import torch

from physics_jepa.losses import TrajectoryCodeLoss
from physics_jepa.model import get_model_and_loss_cnn


def test_trajectory_code_builder_conditions_context_without_labels():
    encoder, predictor, loss = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32], num_res_blocks=[1, 1, 1, 1],
        num_frames=4, in_chans=2, loss_name="trajectory_code_correct",
        trajectory_code_dim=6, trajectory_group_size=2,
    )
    context = torch.randn(4, 2, 4, 32, 32)
    latents = encoder(context)
    conditioning, view_a, view_b, code = encoder.trajectory_code(latents)
    prediction = predictor(latents) + conditioning
    assert prediction.shape == latents.shape
    assert view_a.shape == view_b.shape == code.shape == (2, 6)
    assert isinstance(loss, TrajectoryCodeLoss)


def test_shuffled_control_uses_other_group_code():
    encoder, _, _ = get_model_and_loss_cnn(
        dims=[4, 8, 16, 32], num_res_blocks=[1, 1, 1, 1],
        num_frames=4, in_chans=2, loss_name="trajectory_code_shuffled",
        trajectory_code_dim=6, trajectory_group_size=2,
    )
    latents = torch.randn(4, 32, 2, 2)
    conditioning, _, _, code = encoder.trajectory_code(latents)
    expected = encoder.trajectory_code.conditioner(code.roll(1, dims=0))
    expected = expected.repeat_interleave(2, dim=0).reshape(4, 32, 1, 1)
    torch.testing.assert_close(conditioning, expected)


def test_trajectory_code_loss_backpropagates():
    loss = TrajectoryCodeLoss(sim_coeff=2, code_coeff=1)
    prediction = torch.randn(4, 8, 2, 2, requires_grad=True)
    target = torch.randn_like(prediction)
    view_a = torch.randn(4, 6, requires_grad=True)
    view_b = torch.randn(4, 6, requires_grad=True)
    metrics = loss(prediction, target, code_view_a=view_a, code_view_b=view_b)
    metrics["loss"].backward()
    assert prediction.grad is not None
    assert view_a.grad is not None
    assert torch.isfinite(metrics["loss"])
