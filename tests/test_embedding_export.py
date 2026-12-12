import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/extract_embeddings.py"
SPEC = importlib.util.spec_from_file_location("extract_embeddings", SCRIPT)
extract_embeddings = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extract_embeddings)


class SyntheticWindows(Dataset):
    split = "train"
    subset_indices = None

    def __init__(self, count=7):
        self.index = [(f"sample-{i // 3}.h5", i % 3, i) for i in range(count)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        value = torch.full((2, 2, 3, 3), float(index))
        return {"context": value, "target": value + 1}


class ToyEncoder(nn.Module):
    def forward(self, values):
        return torch.stack((values.mean(dim=1), values.amax(dim=1)), dim=1)


class ToyDualEncoder(ToyEncoder):
    def project_heads(self, values):
        return values[:, :1], values[:, 1:]


def synthetic_metadata(dataset):
    ids = np.asarray(
        [f"{file_id}:{object_id}:{t0}" for file_id, object_id, t0 in dataset.index],
        dtype=str,
    )
    labels = np.asarray([[i, -i] for i in range(len(dataset))], dtype=np.float64)
    return ids, labels


def test_synthetic_export_is_finite_ordered_and_scorer_compatible(tmp_path, monkeypatch):
    dataset = SyntheticWindows()
    monkeypatch.setattr(extract_embeddings, "dataset_metadata", synthetic_metadata)
    embeddings, labels, ids = extract_embeddings.extract_split(
        ToyEncoder(),
        dataset,
        batch_size=3,
        num_workers=0,
        device=torch.device("cpu"),
    )
    arrays = {"num_frames": np.asarray(4, dtype=np.int64)}
    for split in extract_embeddings.SPLITS:
        arrays[f"X_{split}"] = embeddings.copy()
        arrays[f"y_{split}"] = labels.copy()
        arrays[f"ids_{split}"] = ids.copy()

    output = extract_embeddings.save_artifact(tmp_path / "artifact.npz", arrays)
    with np.load(output, allow_pickle=False) as saved:
        assert saved["X_train"].shape == (7, 2)
        assert saved["X_train"].dtype == np.float32
        assert np.isfinite(saved["X_train"]).all()
        assert saved["ids_train"].dtype.kind == "U"
        assert saved["ids_train"].tolist() == ids.tolist()
        np.testing.assert_array_equal(saved["y_train"], labels)
        assert saved["num_frames"].shape == ()


def test_artifact_validation_rejects_duplicate_ids():
    arrays = {"num_frames": np.asarray(4, dtype=np.int64)}
    for split in extract_embeddings.SPLITS:
        arrays[f"X_{split}"] = np.zeros((2, 3), dtype=np.float32)
        arrays[f"y_{split}"] = np.zeros((2, 2), dtype=np.float64)
        arrays[f"ids_{split}"] = np.asarray(["same", "same"], dtype=str)
    with pytest.raises(ValueError, match="duplicate"):
        extract_embeddings.validate_artifact(arrays)


def test_canonical_pool_averages_every_latent_site():
    latents = torch.arange(2 * 3 * 2 * 2 * 2, dtype=torch.float32).reshape(
        2, 3, 2, 2, 2
    )
    torch.testing.assert_close(
        extract_embeddings.canonical_pool(latents),
        latents.mean(dim=(2, 3, 4)),
    )


def test_dual_head_export_views_are_explicit(tmp_path, monkeypatch):
    dataset = SyntheticWindows()
    monkeypatch.setattr(extract_embeddings, "dataset_metadata", synthetic_metadata)
    global_values, _, _ = extract_embeddings.extract_split(
        ToyDualEncoder(), dataset, batch_size=3, num_workers=0,
        device=torch.device("cpu"), embedding_view="global"
    )
    concat_values, _, _ = extract_embeddings.extract_split(
        ToyDualEncoder(), dataset, batch_size=3, num_workers=0,
        device=torch.device("cpu"), embedding_view="concat"
    )
    assert global_values.shape == (7, 1)
    assert concat_values.shape == (7, 2)


def test_load_encoder_uses_checkpoint_to_reconstruct_dual_heads(tmp_path):
    from physics_jepa.utils.model_utils import DualHeadConvEncoder

    encoder = DualHeadConvEncoder(
        dims=[4, 8, 16, 32], num_res_blocks=[1, 1, 1, 1],
        num_frames=4, in_chans=2, head_dim=7
    )
    checkpoint = tmp_path / "dual.pt"
    torch.save(
        {
            "components": [encoder.state_dict()],
            "config": {
                "model": {
                    "loss": "dual_head", "dims": [4, 8, 16, 32],
                    "num_res_blocks": [1, 1, 1, 1],
                },
                "dataset": {"num_frames": 4},
                "train": {"dual_head_dim": 7},
            },
        },
        checkpoint,
    )
    # The static extraction config defaults to VICReg; checkpoint metadata must win.
    class Config(dict):
        __getattr__ = dict.__getitem__

    cfg = Config(
        model=Config(loss="vicreg", dims=[4, 8, 16, 32],
                     num_res_blocks=[1, 1, 1, 1]),
        dataset=Config(num_frames=4, num_chans=2),
        train=Config(fields=None, dual_head_dim=64),
    )
    restored = extract_embeddings.load_encoder(checkpoint, cfg, torch.device("cpu"))
    assert isinstance(restored, DualHeadConvEncoder)
    assert restored.head_dim == 7
