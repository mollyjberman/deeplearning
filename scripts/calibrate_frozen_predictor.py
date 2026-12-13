#!/usr/bin/env python3
"""Calibrate a JEPA predictor while provably preserving its frozen encoder."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.audit_clean_prediction import load_models, pad_time
from scripts.extract_embeddings import build_dataset


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def calibration_parameters(encoder, predictor):
    """Freeze the encoder and return only re-enabled predictor parameters."""

    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    predictor.train()
    for parameter in predictor.parameters():
        parameter.requires_grad_(True)
    return list(predictor.parameters())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from physics_jepa.utils.device import resolve_device
    from physics_jepa.utils.hydra import compose

    device = resolve_device(args.device)
    cfg = compose(args.config)
    encoder, predictor = load_models(args.checkpoint, cfg, device)
    trainable = calibration_parameters(encoder, predictor)
    encoder_before = {
        name: tensor.detach().cpu().clone()
        for name, tensor in encoder.state_dict().items()
    }
    encoder_hash_before = state_fingerprint(encoder_before)
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise RuntimeError("encoder must be frozen before calibration")
    if not trainable or not all(parameter.requires_grad for parameter in trainable):
        raise RuntimeError("predictor has no trainable parameters")

    dataset = build_dataset(args.data, cfg, "train")
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    losses = []
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        context_fields = pad_time(batch["context"].to(device, non_blocking=True))
        target_fields = pad_time(batch["target"].to(device, non_blocking=True))
        with torch.no_grad():
            context = encoder(context_fields)
            target = encoder(target_fields)
        prediction = predictor(context)
        loss = F.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step={step} clean_train_mse={losses[-1]:.8f}", flush=True)

    predictor.eval()
    encoder_after = {
        name: tensor.detach().cpu().clone()
        for name, tensor in encoder.state_dict().items()
    }
    encoder_hash_after = state_fingerprint(encoder_after)
    if encoder_hash_before != encoder_hash_after:
        raise RuntimeError("frozen encoder changed during predictor calibration")
    for name, tensor_before in encoder_before.items():
        if not torch.equal(tensor_before, encoder_after[name]):
            raise RuntimeError(f"frozen encoder tensor changed: {name}")

    original = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    calibrated = {
        "components": [encoder_after, predictor.state_dict()],
        "component_names": ["ConvEncoder", "ConvPredictor"],
        "config": original.get("config", {}),
        "metadata": {
            "kind": "frozen_encoder_predictor_calibration",
            "source_checkpoint": str(Path(args.checkpoint).resolve()),
            "encoder_fingerprint": encoder_hash_after,
            "steps": args.steps,
            "seed": args.seed,
            "noise_std": 0.0,
            "objective": "prediction_mse_only",
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        torch.save(calibrated, temporary_output)
        os.replace(temporary_output, output)
    finally:
        temporary_output.unlink(missing_ok=True)
    receipt = {
        **calibrated["metadata"],
        "output_checkpoint": str(output.resolve()),
        "encoder_unchanged": True,
        "initial_50_step_mean_mse": float(np.mean(losses[:50])),
        "final_50_step_mean_mse": float(np.mean(losses[-50:])),
    }
    receipt_path = Path(args.receipt)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_receipt = receipt_path.with_name(
        f".{receipt_path.name}.{os.getpid()}.tmp"
    )
    try:
        temporary_receipt.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary_receipt, receipt_path)
    finally:
        temporary_receipt.unlink(missing_ok=True)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
