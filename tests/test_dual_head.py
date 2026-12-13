import torch

from physics_jepa.losses import DualHeadJEPALoss


def test_dual_head_loss_routes_gradients_to_both_heads():
    loss_fn = DualHeadJEPALoss(
        sim_coeff=2,
        global_coeff=1,
        dynamic_coeff=1,
        std_coeff=1,
        cov_coeff=1,
        num_slices=8,
        num_dynamic_samples=16,
    )
    prediction = torch.randn(4, 8, 3, 3, requires_grad=True)
    target = torch.randn(4, 8, 3, 3)
    context = torch.randn(4, 8, 3, 3)
    global_prediction = torch.randn(4, 4, 3, 3, requires_grad=True)
    global_target = torch.randn(4, 4, 3, 3, requires_grad=True)
    dynamic_prediction = torch.randn(4, 4, 3, 3, requires_grad=True)
    dynamic_target = torch.randn(4, 4, 3, 3, requires_grad=True)
    dynamic_context = torch.randn(4, 4, 3, 3, requires_grad=True)

    metrics = loss_fn(
        prediction,
        target,
        context,
        global_prediction=global_prediction,
        global_target=global_target,
        dynamic_prediction=dynamic_prediction,
        dynamic_target=dynamic_target,
        dynamic_context=dynamic_context,
    )
    metrics["loss"].backward()
    assert global_prediction.grad is not None
    assert dynamic_prediction.grad is not None
    assert torch.isfinite(metrics["loss"])
