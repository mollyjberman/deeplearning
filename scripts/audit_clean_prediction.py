#!/usr/bin/env python3
"""Audit clean JEPA prediction quality without training or test-set access."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.extract_embeddings import build_dataset, canonical_pool, load_encoder


class StreamingPredictionMetrics:
    """Accumulate scale-aware prediction metrics without retaining latents."""

    def __init__(self):
        self.count = 0
        self.sse_prediction = 0.0
        self.sse_persistence = 0.0
        self.target_sum = 0.0
        self.target_square_sum = 0.0
        self.cosine_sum = 0.0
        self.samples = 0
        self.channel_sse = None
        self.channel_target_sum = None
        self.channel_target_square_sum = None
        self.channel_count = 0

    def update(self, prediction, target, context):
        if prediction.shape != target.shape or context.shape != target.shape:
            raise ValueError("prediction, target, and context shapes must match")
        prediction = prediction.detach().double()
        target = target.detach().double()
        context = context.detach().double()
        error = prediction - target
        persistence_error = context - target
        self.count += target.numel()
        self.sse_prediction += error.square().sum().item()
        self.sse_persistence += persistence_error.square().sum().item()
        self.target_sum += target.sum().item()
        self.target_square_sum += target.square().sum().item()

        flat_prediction = prediction.flatten(1)
        flat_target = target.flatten(1)
        self.cosine_sum += (
            F.cosine_similarity(flat_prediction, flat_target, dim=1, eps=1e-12)
            .sum()
            .item()
        )
        self.samples += target.shape[0]

        channel_dims = (0,) + tuple(range(2, target.ndim))
        channel_sse = error.square().sum(dim=channel_dims).cpu()
        channel_sum = target.sum(dim=channel_dims).cpu()
        channel_square_sum = target.square().sum(dim=channel_dims).cpu()
        positions = target.shape[0] * int(np.prod(target.shape[2:]))
        if self.channel_sse is None:
            self.channel_sse = torch.zeros_like(channel_sse)
            self.channel_target_sum = torch.zeros_like(channel_sum)
            self.channel_target_square_sum = torch.zeros_like(channel_square_sum)
        self.channel_sse += channel_sse
        self.channel_target_sum += channel_sum
        self.channel_target_square_sum += channel_square_sum
        self.channel_count += positions

    def compute(self):
        if not self.count:
            raise ValueError("no observations were accumulated")
        mse = self.sse_prediction / self.count
        persistence_mse = self.sse_persistence / self.count
        target_mean = self.target_sum / self.count
        target_variance = self.target_square_sum / self.count - target_mean**2
        channel_variance = (
            self.channel_target_square_sum / self.channel_count
            - (self.channel_target_sum / self.channel_count).square()
        )
        channel_mse = self.channel_sse / self.channel_count
        standardized_mse = (
            (channel_mse / channel_variance.clamp_min(1e-12)).mean().item()
        )
        return {
            "mse": mse,
            "target_variance": target_variance,
            "normalized_mse": mse / max(target_variance, 1e-12),
            "channel_standardized_mse": standardized_mse,
            "persistence_mse": persistence_mse,
            "persistence_skill": 1.0 - mse / max(persistence_mse, 1e-12),
            "mean_cosine_similarity": self.cosine_sum / self.samples,
            "samples": self.samples,
        }


def load_models(checkpoint_path, cfg, device):
    from physics_jepa.utils.model_utils import ConvPredictor

    encoder = load_encoder(checkpoint_path, cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "components" not in checkpoint or len(checkpoint["components"]) < 2:
        raise ValueError("full training checkpoint with encoder and predictor required")
    predictor = ConvPredictor(dims=list(reversed(list(cfg.model.dims)))[:2])
    state = {
        key.removeprefix("module."): value
        for key, value in checkpoint["components"][1].items()
    }
    predictor.load_state_dict(state, strict=True)
    predictor.to(device).eval()
    for parameter in predictor.parameters():
        parameter.requires_grad_(False)
    return encoder, predictor


def pad_time(tensor):
    return (
        F.pad(tensor, (0, 0, 0, 0, 0, 4 - tensor.shape[2]))
        if tensor.shape[2] < 4
        else tensor
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    from physics_jepa.utils.device import resolve_device
    from physics_jepa.utils.hydra import compose

    device = resolve_device(args.device)
    cfg = compose(args.config)
    encoder, predictor = load_models(args.checkpoint, cfg, device)
    dataset = build_dataset(args.data, cfg, "valid")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    full_metrics = StreamingPredictionMetrics()
    pooled_metrics = StreamingPredictionMetrics()
    with torch.inference_mode():
        for batch in loader:
            context_fields = pad_time(batch["context"].to(device, non_blocking=True))
            target_fields = pad_time(batch["target"].to(device, non_blocking=True))
            context = encoder(context_fields)
            target = encoder(target_fields)
            prediction = predictor(context)
            full_metrics.update(prediction, target, context)
            pooled_metrics.update(
                canonical_pool(prediction),
                canonical_pool(target),
                canonical_pool(context),
            )
    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": "val",
        "noise_std": 0.0,
        "full_latent": full_metrics.compute(),
        "pooled_latent": pooled_metrics.compute(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
