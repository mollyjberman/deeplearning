#!/usr/bin/env python3
"""Build train-fitted PCA artifacts for official validation scoring.

The PCA basis and centering statistics use X_train only. Labels, IDs, and the
frame count are copied unchanged, so each output can be passed to score.py in
validation mode. This is a diagnostic transformation, not a submission model.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.extract_embeddings import save_artifact


DEFAULT_DIMS = (1, 2, 4, 8, 16, 32, 64, 128)


def fit_pca(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("X_train must be a two-dimensional array with two samples")
    mean = values.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(
        values - mean, full_matrices=False
    )
    variances = singular_values**2 / (len(values) - 1)
    total = variances.sum()
    ratios = variances / total if total > 0 else np.zeros_like(variances)
    return mean, right_vectors, ratios


def build_pca_artifacts(source, output_dir, dimensions=DEFAULT_DIMS):
    source = Path(source)
    output_dir = Path(output_dir)
    with np.load(source, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}

    mean, components, ratios = fit_pca(arrays["X_train"])
    valid_dims = sorted({int(dim) for dim in dimensions})
    if not valid_dims or valid_dims[0] < 1 or valid_dims[-1] > components.shape[0]:
        raise ValueError(
            f"PCA dimensions must lie in [1, {components.shape[0]}]"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for dim in valid_dims:
        transformed = {
            key: value.copy()
            for key, value in arrays.items()
            if not key.startswith("X_")
        }
        basis = components[:dim].T
        for split in ("train", "val", "test"):
            transformed[f"X_{split}"] = (
                (np.asarray(arrays[f"X_{split}"], dtype=np.float64) - mean)
                @ basis
            ).astype(np.float32)
        path = output_dir / f"{source.stem}-pca{dim}.npz"
        save_artifact(path, transformed)
        outputs.append(str(path))

    summary = {
        "source": str(source),
        "num_features": int(components.shape[1]),
        "dimensions": valid_dims,
        "explained_variance_ratio": ratios.tolist(),
        "cumulative_explained_variance": np.cumsum(ratios).tolist(),
        "outputs": outputs,
        "fit_split": "train",
    }
    summary_path = output_dir / f"{source.stem}-pca-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary_path, outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dimensions", type=int, nargs="+", default=DEFAULT_DIMS)
    return parser.parse_args()


def main():
    args = parse_args()
    summary, outputs = build_pca_artifacts(
        args.source, args.output_dir, args.dimensions
    )
    for output in outputs:
        print(output)
    print(f"summary: {summary}")


if __name__ == "__main__":
    main()
