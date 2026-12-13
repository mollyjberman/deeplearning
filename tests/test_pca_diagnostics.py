import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_pca_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("build_pca_diagnostics", SCRIPT)
pca_diagnostics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pca_diagnostics)


def test_pca_artifacts_fit_train_and_preserve_contract(tmp_path):
    rng = np.random.default_rng(7)
    train = rng.normal(size=(20, 5)).astype(np.float32)
    arrays = {"num_frames": np.asarray(4, dtype=np.int64)}
    for split, values in {
        "train": train,
        "val": rng.normal(size=(8, 5)).astype(np.float32),
        "test": rng.normal(size=(9, 5)).astype(np.float32),
    }.items():
        arrays[f"X_{split}"] = values
        arrays[f"y_{split}"] = rng.normal(size=(len(values), 2))
        arrays[f"ids_{split}"] = np.asarray(
            [f"{split}-{index}" for index in range(len(values))], dtype=str
        )

    source = tmp_path / "source.npz"
    np.savez_compressed(source, **arrays)
    summary_path, outputs = pca_diagnostics.build_pca_artifacts(
        source, tmp_path / "pca", dimensions=(1, 2, 4)
    )

    assert summary_path.is_file()
    assert len(outputs) == 3
    with np.load(outputs[1], allow_pickle=False) as reduced:
        assert reduced["X_train"].shape == (20, 2)
        assert reduced["X_val"].shape == (8, 2)
        np.testing.assert_allclose(reduced["X_train"].mean(axis=0), 0, atol=1e-6)
        np.testing.assert_array_equal(reduced["ids_test"], arrays["ids_test"])
        np.testing.assert_array_equal(reduced["y_val"], arrays["y_val"])


def test_pca_orders_components_by_explained_variance():
    rng = np.random.default_rng(3)
    values = rng.normal(size=(200, 3)) * np.asarray([8.0, 2.0, 0.2])
    _, _, ratios = pca_diagnostics.fit_pca(values)
    assert np.all(ratios[:-1] >= ratios[1:])
    assert ratios[0] > 0.8
    np.testing.assert_allclose(ratios.sum(), 1.0)
