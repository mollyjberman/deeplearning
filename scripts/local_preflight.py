#!/usr/bin/env python3
"""Run a dataset-free JEPA training, restart, and export preflight locally."""

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from physics_jepa.checkpointing import (
    atomic_save_checkpoint,
    build_training_checkpoint,
    load_training_checkpoint,
)
from physics_jepa.losses import build_jepa_loss
from physics_jepa.utils.device import resolve_device
from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, CosineLRScheduler
from scripts.extract_embeddings import canonical_pool, save_artifact


def build_components(device):
    dims = [4, 8, 12, 16]
    encoder = ConvEncoder(
        in_chans=2,
        num_res_blocks=[1, 1, 1, 1],
        dims=dims,
        num_frames=4,
    ).to(device)
    predictor = ConvPredictor(dims=list(reversed(dims))[:2]).to(device)
    loss = build_jepa_loss(
        "hierarchical_sigreg",
        sim_coeff=2.0,
        global_coeff=0.1,
        local_coeff=0.1,
        dynamic_coeff=0.1,
        dynamic_type="variance",
        num_slices=4,
        num_local_samples=16,
        num_dynamic_samples=16,
        sigreg_t_points=5,
        sigreg_slice_chunk_size=4,
        sigreg_seed=7,
    ).to(device)
    return [encoder, predictor], loss


def forward_loss(components, loss_module, context, target):
    encoder, predictor = components
    context_embedding = encoder(context)
    target_embedding = encoder(target)
    prediction = predictor(context_embedding)
    return loss_module(
        prediction.unsqueeze(2),
        target_embedding.unsqueeze(2),
        context=context_embedding.unsqueeze(2),
    )


def make_optimizer_and_scheduler(components):
    optimizer = torch.optim.AdamW(
        [parameter for module in components for parameter in module.parameters()],
        lr=1e-3,
        weight_decay=0.05,
    )
    scheduler = CosineLRScheduler(
        optimizer,
        base_value=1e-3,
        final_value=1e-5,
        steps=4,
        warmup_steps=1,
        start_warmup_value=1e-5,
    )
    return optimizer, scheduler


def run(args):
    if args.steps < 1:
        raise ValueError("steps must be positive")
    device = resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    components, loss_module = build_components(device)
    optimizer, scheduler = make_optimizer_and_scheduler(components)
    losses = []
    last_context = None
    for step in range(args.steps):
        generator = torch.Generator(device="cpu").manual_seed(args.seed + step)
        context = torch.randn(2, 2, 4, 32, 32, generator=generator).to(device)
        target = context + 0.05 * torch.randn(
            context.shape, generator=generator
        ).to(device)
        loss_dict = forward_loss(components, loss_module, context, target)
        loss = loss_dict["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
        last_context = context

    output_owner = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_owner = tempfile.TemporaryDirectory(prefix="jepa-local-preflight-")
        output_dir = Path(output_owner.name)

    checkpoint_path = output_dir / "checkpoint.pt"
    checkpoint = build_training_checkpoint(
        model_components=components,
        loss_module=loss_module,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=0,
        batch_in_epoch=args.steps,
        global_step=args.steps,
        config={"device": args.device, "synthetic": True},
        metadata={"purpose": "local_preflight"},
    )
    atomic_save_checkpoint(checkpoint, checkpoint_path)

    restored_components, restored_loss = build_components(device)
    restored_optimizer, restored_scheduler = make_optimizer_and_scheduler(
        restored_components
    )
    restored = load_training_checkpoint(
        checkpoint_path,
        model_components=restored_components,
        loss_module=restored_loss,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        map_location=device,
        restore_rng=False,
    )

    restored_components[0].eval()
    with torch.inference_mode():
        embedding = canonical_pool(restored_components[0](last_context)).cpu().numpy()
    arrays = {"num_frames": np.asarray(4, dtype=np.int64)}
    for split in ("train", "val", "test"):
        arrays[f"X_{split}"] = embedding.astype(np.float32)
        arrays[f"y_{split}"] = np.zeros((len(embedding), 2), dtype=np.float64)
        arrays[f"ids_{split}"] = np.asarray(
            [f"synthetic-{split}-{index}" for index in range(len(embedding))]
        )
    artifact_path = save_artifact(output_dir / "embeddings.npz", arrays)

    result = {
        "status": "passed",
        "device": str(device),
        "steps": args.steps,
        "losses": losses,
        "checkpoint_global_step": restored["global_step"],
        "embedding_shape": list(embedding.shape),
        "checkpoint": str(checkpoint_path),
        "artifact": str(artifact_path),
        "artifacts_temporary": output_owner is not None,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if output_owner is not None:
        output_owner.cleanup()
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
