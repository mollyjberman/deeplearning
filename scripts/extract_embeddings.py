#!/usr/bin/env python3
"""Extract deterministic, scorer-compatible embeddings from a frozen encoder."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

SPLITS = {"train": "train", "val": "valid", "test": "test"}
MAX_DIM = 1024


def canonical_pool(latents):
    """Pool every non-batch, non-channel latent axis."""

    if latents.ndim < 3:
        raise ValueError(f"encoder output must be B x C x ..., got {latents.shape}")
    return latents.mean(dim=tuple(range(2, latents.ndim)))


def load_encoder(checkpoint_path, cfg, device):
    """Construct the configured encoder and load it from a full or encoder checkpoint."""

    from physics_jepa.utils.model_utils import (
        ConvEncoder,
        DualHeadConvEncoder,
        TrajectoryCode,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    saved_model = saved.get("model", {})
    saved_train = saved.get("train", {})
    in_channels = (
        len(cfg.train.fields)
        if cfg.train.get("fields", None) is not None
        else int(cfg.dataset.num_chans)
    )
    encoder_class = (
        DualHeadConvEncoder
        if saved_model.get("loss", cfg.model.get("loss", "vicreg")) == "dual_head"
        else ConvEncoder
    )
    encoder_kwargs = dict(
        dims=list(cfg.model.dims),
        num_res_blocks=list(cfg.model.num_res_blocks),
        num_frames=int(cfg.dataset.num_frames),
        in_chans=in_channels,
    )
    if encoder_class is DualHeadConvEncoder:
        encoder_kwargs["head_dim"] = int(
            saved_train.get("dual_head_dim", cfg.train.get("dual_head_dim", 64))
        )
    encoder = encoder_class(**encoder_kwargs)
    saved_loss = saved_model.get("loss", cfg.model.get("loss", "vicreg"))
    if str(saved_loss).startswith("trajectory_code_"):
        encoder.trajectory_code = TrajectoryCode(
            encoder.dims[-1],
            code_dim=int(saved_train.get("trajectory_code_dim", 32)),
            group_size=int(saved_train.get("trajectory_group_size", 4)),
            mode=str(saved_loss).removeprefix("trajectory_code_"),
        )
    if isinstance(checkpoint, dict) and "components" in checkpoint:
        if not checkpoint["components"]:
            raise ValueError("full checkpoint contains no model components")
        saved_dataset = saved.get("dataset", {})
        expected = {
            "dims": list(cfg.model.dims),
            "num_res_blocks": list(cfg.model.num_res_blocks),
            "num_frames": int(cfg.dataset.num_frames),
        }
        observed = {
            "dims": list(saved_model.get("dims", expected["dims"])),
            "num_res_blocks": list(
                saved_model.get("num_res_blocks", expected["num_res_blocks"])
            ),
            "num_frames": int(
                saved_dataset.get("num_frames", expected["num_frames"])
            ),
        }
        if observed != expected:
            raise ValueError(
                "extraction config does not match checkpoint architecture: "
                f"expected {expected}, checkpoint has {observed}"
            )
        state = checkpoint["components"][0]
    elif isinstance(checkpoint, dict) and "encoder" in checkpoint:
        state = checkpoint["encoder"]
    elif isinstance(checkpoint, dict):
        state = checkpoint
    else:
        raise ValueError("checkpoint is not a state dictionary")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    encoder.load_state_dict(state, strict=True)
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def dataset_metadata(dataset):
    """Return scorer IDs and raw labels in the dataset's exact index order."""

    indices = dataset.index
    if dataset.subset_indices is not None:
        indices = [indices[index] for index in dataset.subset_indices]

    labels_by_file = {}
    ids, labels = [], []
    for file_id, object_id, t0 in indices:
        if file_id not in labels_by_file:
            with h5py.File(dataset.data_dir / file_id, "r") as handle:
                labels_by_file[file_id] = (
                    float(handle["scalars"]["alpha"][()]),
                    float(handle["scalars"]["zeta"][()]),
                )
        ids.append(f"{file_id}:{object_id}:{t0}")
        labels.append(labels_by_file[file_id])
    return np.asarray(ids, dtype=str), np.asarray(labels, dtype=np.float64)


def extract_split(
    encoder, dataset, *, batch_size, num_workers, device, embedding_view="base"
):
    """Extract one split without shuffling or stochastic model behavior."""

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=device.type == "cuda",
        persistent_workers=int(num_workers) > 0,
    )
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            context = batch["context"].to(device, non_blocking=True)
            latents = encoder(context)
            if embedding_view in {"trajectory_code", "trajectory_concat"}:
                if not hasattr(encoder, "trajectory_code"):
                    raise ValueError("trajectory view requires a trajectory-code encoder")
                pooled_base = canonical_pool(latents)
                code = encoder.trajectory_code.encode_windows(latents)
                pooled = code if embedding_view == "trajectory_code" else torch.cat(
                    (pooled_base, code), dim=1
                )
                chunks.append(pooled.float().cpu().numpy())
                continue
            if embedding_view != "base":
                if not hasattr(encoder, "project_heads"):
                    raise ValueError(
                        f"embedding view {embedding_view!r} requires a dual-head encoder"
                    )
                global_latents, dynamic_latents = encoder.project_heads(latents)
                if embedding_view == "global":
                    latents = global_latents
                elif embedding_view == "dynamic":
                    latents = dynamic_latents
                elif embedding_view == "concat":
                    latents = torch.cat((global_latents, dynamic_latents), dim=1)
                else:
                    raise ValueError(f"unknown embedding view {embedding_view!r}")
            pooled = canonical_pool(latents)
            chunks.append(pooled.float().cpu().numpy())
    if not chunks:
        raise ValueError(f"split {dataset.split!r} contains no samples")
    embeddings = np.concatenate(chunks, axis=0)
    ids, labels = dataset_metadata(dataset)
    if len(embeddings) != len(ids):
        raise RuntimeError("embedding and metadata counts differ")
    return embeddings, labels, ids


def validate_artifact(arrays, splits=SPLITS):
    """Validate the format and alignment invariants required by score.py."""

    frames = np.asarray(arrays.get("num_frames"))
    if frames.shape != () or frames.dtype.kind not in "iu" or int(frames) < 1:
        raise ValueError("num_frames must be a positive scalar integer")
    dimensions = None
    for split in splits:
        embeddings = np.asarray(arrays[f"X_{split}"])
        labels = np.asarray(arrays[f"y_{split}"])
        ids = np.asarray(arrays[f"ids_{split}"])
        if embeddings.ndim != 2 or not 1 <= embeddings.shape[1] <= MAX_DIM:
            raise ValueError(f"X_{split} must be N x d with 1 <= d <= {MAX_DIM}")
        if dimensions is None:
            dimensions = embeddings.shape[1]
        elif embeddings.shape[1] != dimensions:
            raise ValueError("embedding dimensions differ between splits")
        if labels.shape != (len(embeddings), 2):
            raise ValueError(f"y_{split} must have shape N x 2")
        if ids.shape != (len(embeddings),) or ids.dtype.kind != "U":
            raise ValueError(f"ids_{split} must be a one-dimensional Unicode array")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError(f"ids_{split} contains duplicate sample IDs")
        if not np.isfinite(embeddings).all() or not np.isfinite(labels).all():
            raise ValueError(f"{split} contains NaN or infinity")
    return True


def save_artifact(output, arrays, splits=SPLITS):
    """Validate and atomically save a compressed NPZ artifact."""

    validate_artifact(arrays, splits=splits)
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("output path must end in .npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def build_dataset(data, cfg, split):
    # Keep artifact validation and unit tests usable without the optional
    # cluster dataset package; real extraction imports it here.
    from physics_jepa.data import WellDatasetForJEPA

    resolution = cfg.dataset.get("resolution", None)
    if isinstance(resolution, int):
        resolution = (resolution, resolution)
    return WellDatasetForJEPA(
        data_dir=data,
        num_frames=int(cfg.dataset.num_frames),
        split=split,
        resolution=resolution,
        stride=1,
        noise_std=0.0,
        include_labels=False,
        seed=int(cfg.train.get("seed", 42)),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True, help="active_matter dataset directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--embedding-view",
        choices=("base", "global", "dynamic", "concat", "trajectory_code", "trajectory_concat"),
        default="base",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(SPLITS),
        default=["train", "val"],
        help=(
            "dataset splits to extract (default: train val); "
            "the guarded frozen-artifact job explicitly requests test"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch size must be positive and worker count nonnegative")
    from physics_jepa.utils.device import resolve_device

    device = resolve_device(args.device)
    from physics_jepa.utils.hydra import compose

    cfg = compose(args.config)
    encoder = load_encoder(args.checkpoint, cfg, device)
    arrays = {"num_frames": np.asarray(int(cfg.dataset.num_frames), dtype=np.int64)}
    selected_splits = {split: SPLITS[split] for split in args.splits}
    for output_split, data_split in selected_splits.items():
        dataset = build_dataset(args.data, cfg, data_split)
        embeddings, labels, ids = extract_split(
            encoder,
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            embedding_view=args.embedding_view,
        )
        arrays[f"X_{output_split}"] = embeddings
        arrays[f"y_{output_split}"] = labels
        arrays[f"ids_{output_split}"] = ids
        print(f"{output_split}: {embeddings.shape}", flush=True)
    path = save_artifact(args.output, arrays, splits=selected_splits)
    print(f"saved validated artifact to {path}", flush=True)


if __name__ == "__main__":
    main()
