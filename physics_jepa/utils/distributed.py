"""Small, testable helpers for device placement and DDP wrapping."""

from torch.nn.parallel import DistributedDataParallel


def prepare_model_components(
    model_components,
    device,
    world_size,
    ddp_cls=DistributedDataParallel,
):
    """Move components to ``device`` and retain any required DDP wrappers."""

    moved = [component.to(device) for component in model_components]
    if world_size <= 1:
        return moved

    device_ids = [device.index] if getattr(device, "type", None) == "cuda" else None
    return [ddp_cls(component, device_ids=device_ids) for component in moved]
