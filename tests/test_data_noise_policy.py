import pytest

pytest.importorskip("the_well")

import physics_jepa.data as data_module


class ConfigNode(dict):
    """Small attribute-access mapping matching the loader's config contract."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def _minimal_config(**train_overrides):
    train = {
        "batch_size": 8,
        "include_labels": False,
        "noise_std": 1.0,
        "seed": 42,
    }
    train.update(train_overrides)
    return ConfigNode(
        dataset=ConfigNode(name="active_matter", num_frames=4),
        train=ConfigNode(train),
    )


def test_noise_policy_is_forwarded_to_train_and_validation_loaders(monkeypatch):
    calls = []

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(data_module, "get_train_dataloader", capture)
    monkeypatch.setattr(data_module, "get_val_dataloader", capture)
    cfg = _minimal_config(context_noise_std=0.1, target_noise_std=0.0)

    data_module.get_train_dataloader_from_cfg(cfg)
    data_module.get_val_dataloader_from_cfg(cfg)

    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["noise_std"] == 1.0
        assert kwargs["context_noise_std"] == 0.1
        assert kwargs["target_noise_std"] == 0.0


def test_absent_stream_noise_settings_preserve_legacy_fallback(monkeypatch):
    captured = {}

    def capture(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(data_module, "get_train_dataloader", capture)
    data_module.get_train_dataloader_from_cfg(_minimal_config())

    assert captured["noise_std"] == 1.0
    assert captured["context_noise_std"] is None
    assert captured["target_noise_std"] is None
