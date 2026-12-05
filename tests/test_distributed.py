import torch
from torch import nn

from physics_jepa.utils.distributed import prepare_model_components


def test_single_process_preparation_retains_moved_components():
    components = [nn.Linear(2, 3), nn.Linear(3, 1)]

    prepared = prepare_model_components(
        components,
        device=torch.device("cpu"),
        world_size=1,
    )

    assert prepared == components
    assert all(next(component.parameters()).device.type == "cpu" for component in prepared)


def test_multi_process_preparation_retains_wrappers():
    wrapped = []

    class FakeDDP:
        def __init__(self, component, device_ids):
            self.component = component
            self.device_ids = device_ids
            wrapped.append(self)

    components = [nn.Linear(2, 3), nn.Linear(3, 1)]
    prepared = prepare_model_components(
        components,
        device=torch.device("cpu"),
        world_size=2,
        ddp_cls=FakeDDP,
    )

    assert prepared == wrapped
    assert len(prepared) == 2
    assert all(item.device_ids is None for item in prepared)
    assert [item.component for item in prepared] == components
