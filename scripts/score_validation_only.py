#!/usr/bin/env python3
"""Score train/validation-only embeddings without opening the test split."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


FOLDERS = {"train": "train", "val": "valid"}
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
NEIGHBOURS = (5, 10, 20, 50)
MAX_DIM = 1024


def reference(data_dir, num_frames):
    references = {}
    for split, folder_name in FOLDERS.items():
        labels = {}
        folder = Path(data_dir) / "data" / folder_name
        paths = sorted([*folder.rglob("*.h5"), *folder.rglob("*.hdf5")])
        for path in paths:
            with h5py.File(path, "r") as handle:
                field = handle["t0_fields"][next(iter(handle["t0_fields"]))]
                n_objects, n_steps = field.shape[:2]
                label = (
                    float(handle["scalars"]["alpha"][()]),
                    float(handle["scalars"]["zeta"][()]),
                )
            for object_id in range(n_objects):
                for t0 in range(n_steps - 2 * num_frames + 1):
                    labels[f"{path.name}:{object_id}:{t0}"] = label
        if not labels:
            raise ValueError(f"no {folder_name} samples found under {data_dir}")
        references[split] = labels
    return references


def load(path, data_dir):
    data = np.load(path)
    frames = np.asarray(data["num_frames"])
    if frames.shape != () or frames.dtype.kind not in "iu" or int(frames) < 1:
        raise ValueError("num_frames must be a positive scalar integer")
    frames = int(frames)
    expected = reference(data_dir, frames)
    features, labels = {}, {}
    dimension = None
    for split in FOLDERS:
        features[split] = np.asarray(data[f"X_{split}"])
        given_labels = np.asarray(data[f"y_{split}"], dtype=np.float64)
        ids = np.asarray(data[f"ids_{split}"])
        if features[split].ndim != 2 or not 1 <= features[split].shape[1] <= MAX_DIM:
            raise ValueError(f"X_{split} must be N x d with 1 <= d <= {MAX_DIM}")
        dimension = features[split].shape[1] if dimension is None else dimension
        if features[split].shape[1] != dimension:
            raise ValueError("embedding dimensions differ between train and val")
        if ids.dtype.kind != "U" or ids.shape != (len(features[split]),):
            raise ValueError(f"ids_{split} must be a one-dimensional Unicode array")
        id_list = ids.tolist()
        if len(set(id_list)) != len(id_list):
            raise ValueError(f"ids_{split} contains duplicate samples")
        missing = expected[split].keys() - set(id_list)
        extra = set(id_list) - expected[split].keys()
        if missing or extra:
            raise ValueError(f"ids_{split} has {len(missing)} missing and {len(extra)} extra samples")
        labels[split] = np.asarray([expected[split][item] for item in id_list])
        if given_labels.shape != labels[split].shape or not np.isclose(
            given_labels, labels[split], rtol=1e-4, atol=1e-4
        ).all():
            raise ValueError(f"y_{split} is not aligned with the official labels")
        if not np.isfinite(features[split]).all():
            raise ValueError(f"X_{split} contains NaN or infinity")
        features[split] = features[split].astype(np.float64)
    return features, labels, frames


def mse(model, features, labels):
    return ((model.predict(features) - labels) ** 2).mean(axis=0)


def score(path, data_dir):
    features, labels, frames = load(path, data_dir)
    feature_scaler = StandardScaler().fit(features["train"])
    label_scaler = StandardScaler().fit(labels["train"])
    features = {key: feature_scaler.transform(value) for key, value in features.items()}
    labels = {key: label_scaler.transform(value) for key, value in labels.items()}
    linear_models = {
        penalty: Ridge(alpha=penalty).fit(features["train"], labels["train"])
        for penalty in PENALTIES
    }
    penalty = min(
        PENALTIES,
        key=lambda value: mse(linear_models[value], features["val"], labels["val"]).mean(),
    )
    knn_models = {
        neighbors: KNeighborsRegressor(n_neighbors=neighbors).fit(
            features["train"], labels["train"]
        )
        for neighbors in NEIGHBOURS
    }
    neighbors = min(
        NEIGHBOURS,
        key=lambda value: mse(knn_models[value], features["val"], labels["val"]).mean(),
    )
    return (
        frames,
        features["train"].shape[1],
        penalty,
        mse(linear_models[penalty], features["val"], labels["val"]),
        neighbors,
        mse(knn_models[neighbors], features["val"], labels["val"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    print("MSE on val (train/validation-only workflow)")
    print(f"{'file':<24} {'F':>2} {'linear α':>9} {'linear ζ':>9} {'linear':>7} {'λ':>6} {'kNN α':>7} {'kNN ζ':>7} {'kNN':>7} {'k':>3}")
    for path in args.paths:
        frames, _, penalty, linear, neighbors, knn = score(path, args.data)
        print(
            f"{path:<24} {frames:2d} {linear[0]:9.4f} {linear[1]:9.4f} "
            f"{linear.mean():7.4f} {penalty:6g} {knn[0]:7.4f} {knn[1]:7.4f} "
            f"{knn.mean():7.4f} {neighbors:3d}"
        )


if __name__ == "__main__":
    main()
