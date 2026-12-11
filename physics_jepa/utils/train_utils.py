import torch
import torch.distributed as dist
import torch.nn.functional as F
import os
import math
import json
from datetime import datetime, timezone
from pathlib import Path


def should_step_optimizer(batch_index, grad_accum_steps):
    """Return true after a complete one-indexed accumulation window."""

    if int(grad_accum_steps) <= 0:
        raise ValueError("grad_accum_steps must be positive")
    return (int(batch_index) + 1) % int(grad_accum_steps) == 0


def incomplete_gradient_scale(num_batches, grad_accum_steps):
    """Correct final partial-window gradients that were divided by full size."""

    if int(grad_accum_steps) <= 0:
        raise ValueError("grad_accum_steps must be positive")
    remainder = int(num_batches) % int(grad_accum_steps)
    return 1.0 if remainder == 0 else int(grad_accum_steps) / remainder


def optimizer_update_counts(
    *,
    batches_per_epoch,
    num_epochs,
    grad_accum_steps,
    warmup_epochs=0,
    explicit_warmup_steps=0,
):
    """Count updates when partial accumulation is flushed each epoch."""

    batches_per_epoch = int(batches_per_epoch)
    num_epochs = int(num_epochs)
    grad_accum_steps = int(grad_accum_steps)
    if batches_per_epoch <= 0 or num_epochs <= 0 or grad_accum_steps <= 0:
        raise ValueError("batch, epoch, and accumulation counts must be positive")
    updates_per_epoch = math.ceil(batches_per_epoch / grad_accum_steps)
    total_updates = num_epochs * updates_per_epoch
    epoch_warmup_updates = int(warmup_epochs) * updates_per_epoch
    explicit_warmup_updates = math.ceil(
        max(0, int(explicit_warmup_steps)) / grad_accum_steps
    )
    warmup_updates = min(
        total_updates,
        max(epoch_warmup_updates, explicit_warmup_updates),
    )
    return updates_per_epoch, total_updates, warmup_updates

def ddp_setup():
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", dist.get_rank())))

def gather_losses_and_report(epoch_losses_dict, other_metrics, rank, world_size, split='train', num_steps=None, dry_run=True):
    if world_size > 1:
        epoch_losses_dict = {k: torch.stack(v) for k, v in epoch_losses_dict.items()}
        
        if rank == 0:
            gathered_losses_dicts = {loss_name: [torch.empty_like(loss_tensor) for _ in range(world_size)] for loss_name, loss_tensor in epoch_losses_dict.items()}
        else:
            gathered_losses_dicts = {loss_name: None for loss_name in epoch_losses_dict.keys()}

        for loss_name, loss_tensor in epoch_losses_dict.items():
            dist.gather(loss_tensor, gathered_losses_dicts[loss_name])
    else:
        gathered_losses_dicts = epoch_losses_dict

    to_report = None
    if rank == 0:
        to_report = compute_metric_means(gathered_losses_dicts, split=split, num_steps=num_steps)
        to_report.update(other_metrics)
        if not dry_run:
            import wandb

            wandb.log(to_report)
    
    del gathered_losses_dicts

    return to_report

def compute_metric_means(loss_dict, split='train', num_steps=None):
    # losses shape: [world_size, num_steps]
    return {f"{split}/{loss_name}": torch.stack(loss_arr).cpu().mean().item() for loss_name, loss_arr in loss_dict.items()}


def append_jsonl_metrics(path, metrics, *, event="metrics"):
    """Append one durable, machine-readable rank-zero metrics record.

    Callers are responsible for invoking this only on rank zero.  The file is
    deliberately append-only so resumed and requeued jobs retain their earlier
    history.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": str(event),
    }
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        elif hasattr(value, "item"):
            value = value.item()
        record[str(key)] = value
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return record

def accuracy(pred, labels):
    pred = pred.squeeze()
    labels = labels.squeeze()
    if len(pred.shape) == 1:
        pred = torch.round(F.sigmoid(pred))
    else:
        pred = torch.argmax(pred, dim=1)
    return (pred == labels).sum() / len(pred)
