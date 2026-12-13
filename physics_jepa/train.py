import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import IterableDataset
from torch.nn import MSELoss

import os
from pathlib import Path
from tqdm import tqdm
from einops import rearrange
import wandb
from omegaconf import OmegaConf
from collections import defaultdict
import datetime
import gc
import signal
import random
import numpy as np

from .data import get_train_dataloader_from_cfg, get_val_dataloader_from_cfg, get_dataset_metadata
from .model import get_model_and_loss_cnn, get_autoencoder
from .utils.model_utils import CosineLRScheduler
from .utils.distributed import prepare_model_components
from .utils.data_utils import mae
from .utils.hydra import compose
from .utils.misc import distprint
from .utils.train_utils import (
    append_jsonl_metrics,
    ddp_setup,
    gather_losses_and_report,
    incomplete_gradient_scale,
    optimizer_update_counts,
    should_step_optimizer,
)
from .utils.model_summary import summarize_convs
from .utils.device import empty_device_cache, resolve_device
from .attentive_pooler import AttentiveClassifier
from .checkpointing import (
    atomic_save_checkpoint,
    build_training_checkpoint,
    latest_valid_checkpoint,
    load_training_checkpoint,
    source_metadata,
    unwrap_module,
)
from .data_contracts import enforce_label_free_pretraining

class Trainer:
    def __init__(self, cfg, stage="train"):
        self.cfg = cfg
        self.train_cfg = cfg[stage]
        enforce_label_free_pretraining(
            stage=stage,
            objective=self.cfg.model.objective,
            include_labels=self.train_cfg.get("include_labels", False),
        )

        if self.cfg.model.get("vit_equivalency", None) == 'tiny':
            assert self.cfg.model.dims[-1] == 384, "dims must be [48, 96, 192, 384] for tiny vit equivalency"
            assert self.cfg.dataset.get('resolution', None) == 224, "resolution must be 224 for tiny vit equivalency"
            assert self.cfg.dataset.get('num_frames', None) == 4, "num_frames must be 4 for current implementation of tiny vit equivalency"

        if os.environ.get("LOCAL_RANK", None) is not None:
            ddp_setup()
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            local_rank = int(os.environ["LOCAL_RANK"])
            self.device = torch.device("cuda", local_rank)
        else:
            self.rank = 0
            self.world_size = 1
            self.device = resolve_device(self.cfg.get("device", "auto"))
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)

        seed = int(self.train_cfg.get("seed", 42)) + self.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        distprint(f"compute device: {self.device}", local_rank=self.rank)

        distprint(OmegaConf.to_yaml(self.cfg, resolve=True), local_rank=self.rank)

        self.train_loader = get_train_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.val_loader = get_val_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.is_iterable_dataset = isinstance(self.train_loader.dataset, IterableDataset)
        self._checkpoint_requested = False
        self._terminate_after_checkpoint = False
        if self.rank == 0:
            signal.signal(signal.SIGUSR1, self._handle_preemption_signal)
            signal.signal(signal.SIGTERM, self._handle_preemption_signal)

    def _handle_preemption_signal(self, signum, _frame):
        """Request a safe checkpoint at the next optimizer boundary."""

        self._checkpoint_requested = True
        self._terminate_after_checkpoint = True
        print(
            f"received signal {signum}; checkpointing at the next optimizer boundary",
            flush=True,
        )

    def train(self):
        if self.is_iterable_dataset:
            distprint(f"Running on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)
        else:
            distprint(f"Loaded {len(self.train_loader)} training batches per device on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)

        model_components, loss_fn = self.get_model_components()
        
        # Get weight decay from config, default to 0.05 if not specified
        weight_decay = self.train_cfg.get("weight_decay", 0.05)
        
        optimizer = torch.optim.AdamW(
            [p for component in model_components for p in list(component.parameters())], 
            lr=self.train_cfg.lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )

        run_name = f"{self.cfg.dataset.name}-{self.cfg.dataset.num_frames}frames-{self.cfg.model.name}-{self.cfg.model.objective}"
        if self.train_cfg.get("run_name", None) is not None:
            run_name = f"{run_name}-{self.train_cfg.run_name}"
        if self.rank == 0 and not self.cfg.dry_run:
            wandb.init(project="physics-jepa" if 'seed' not in self.cfg.out_path else "physics-jepa-seeds",
                name=run_name,
                config=OmegaConf.to_container(self.cfg))

        self.training_loop(model_components, loss_fn, optimizer, run_name)

        if self.device.type == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
            distprint(
                f"peak CUDA memory: allocated={peak_allocated:.3f} GiB, "
                f"reserved={peak_reserved:.3f} GiB",
                local_rank=self.rank,
            )

        if self.world_size > 1:
            dist.destroy_process_group()
    
    def set_up_gradient_accumulation(self):
        actual_global_batch_size = self.train_cfg.batch_size * self.world_size
        return max(self.train_cfg.get("target_global_batch_size", 256) // actual_global_batch_size, 1)

    def training_loop(self, model_components, loss_fn, optimizer, run_name):
        grad_accum_steps = self.set_up_gradient_accumulation()
        distprint(f"using gradient accumulation with {grad_accum_steps} steps", local_rank=self.rank)

        batches_per_epoch = int(
            self.train_cfg.get("steps", len(self.train_loader))
        )
        if not self.is_iterable_dataset:
            batches_per_epoch = min(batches_per_epoch, len(self.train_loader))
        max_steps = self.train_cfg.get("max_steps", None)
        if max_steps is not None:
            max_steps = int(max_steps)
            if max_steps <= 0:
                raise ValueError("train.max_steps must be positive")
        steps = self.train_cfg.num_epochs * batches_per_epoch
        if max_steps is not None:
            steps = min(steps, max_steps)

        # Setup cosine LR scheduler with warmup
        if self.train_cfg.get("lr_scheduler", None) == "cosine":
            max_lr = self.train_cfg.get("lr", self.train_cfg.lr)
            min_lr = self.train_cfg.get("min_lr", 1e-6)
            scheduler_batches_per_epoch = (
                steps if max_steps is not None else batches_per_epoch
            )
            scheduler_num_epochs = 1 if max_steps is not None else self.train_cfg.num_epochs
            _, total_updates, warmup_updates = optimizer_update_counts(
                batches_per_epoch=scheduler_batches_per_epoch,
                num_epochs=scheduler_num_epochs,
                grad_accum_steps=grad_accum_steps,
                warmup_epochs=self.train_cfg.get(
                    "lr_scheduler_warmup_epochs", 0
                ),
                explicit_warmup_steps=self.train_cfg.get(
                    "lr_scheduler_warmup_steps", 0
                ),
            )
            
            distprint(f"using cosine scheduler with max_lr {max_lr}, min_lr {min_lr}, warmup_steps {warmup_updates}, total_updates {total_updates}", local_rank=self.rank)

            # Use the existing cosine_scheduler function
            lr_scheduler = CosineLRScheduler(
                optimizer,
                step=self.train_cfg.get("start_step", 0) // grad_accum_steps,
                base_value=max_lr,
                final_value=min_lr,
                steps=total_updates,
                warmup_steps=warmup_updates,
                start_warmup_value=min_lr
            )
        else:
            lr_scheduler = None

        if not self.is_iterable_dataset:
            distprint(f"starting to train w/ {len(self.train_loader)} batches per device", local_rank=self.rank)

        configured_run_dir = self.train_cfg.get("run_dir", None)
        if configured_run_dir:
            out_path = Path(configured_run_dir)
        else:
            date_str = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            out_path = Path(self.cfg.out_path) / f"{run_name}_{date_str}"
        if self.rank == 0:
            out_path.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(self.cfg, out_path / "config.yaml")
        metrics_path = out_path / "metrics.jsonl"
        if self.rank == 0:
            append_jsonl_metrics(
                metrics_path,
                {
                    "run_name": run_name,
                    "world_size": self.world_size,
                    "device": str(self.device),
                    "total_batches": steps,
                    "gradient_accumulation_steps": grad_accum_steps,
                    "total_optimizer_updates": (
                        total_updates if lr_scheduler is not None else None
                    ),
                    "warmup_optimizer_updates": (
                        warmup_updates if lr_scheduler is not None else None
                    ),
                },
                event="run_start",
            )

        resume_setting = self.train_cfg.get("resume_from", None)
        resume_path = None
        if resume_setting == "auto":
            resume_path = latest_valid_checkpoint(out_path)
        elif resume_setting:
            resume_path = Path(resume_setting)
            if not resume_path.is_file():
                raise FileNotFoundError(
                    f"resume checkpoint does not exist: {resume_path}"
                )

        start_epoch = 0
        start_batch = 0
        global_step = int(self.train_cfg.get("start_step", 0))
        if resume_path is not None:
            checkpoint = load_training_checkpoint(
                resume_path,
                model_components=model_components,
                loss_module=loss_fn,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                map_location=self.device,
            )
            start_epoch = checkpoint["epoch"]
            start_batch = checkpoint["batch_in_epoch"]
            global_step = checkpoint["global_step"]
            distprint(
                f"resumed {resume_path} at epoch {start_epoch}, "
                f"batch {start_batch}, global step {global_step}",
                local_rank=self.rank,
            )
        checkpoint_metadata = source_metadata(Path(__file__).resolve().parents[1])
        checkpoint_metadata["resume_source"] = (
            str(resume_path) if resume_path is not None else None
        )
        last_checkpoint_step = global_step

        def save_full_checkpoint(epoch, batch_in_epoch, reason):
            nonlocal last_checkpoint_step
            if self.rank != 0:
                return None
            checkpoint_metadata["save_reason"] = reason
            checkpoint = build_training_checkpoint(
                model_components=model_components,
                loss_module=loss_fn,
                optimizer=optimizer,
                scheduler=lr_scheduler,
                epoch=epoch,
                batch_in_epoch=batch_in_epoch,
                global_step=global_step,
                config=OmegaConf.to_container(self.cfg, resolve=True),
                metadata=checkpoint_metadata,
            )
            path = out_path / f"checkpoint-{global_step:09d}.pt"
            atomic_save_checkpoint(checkpoint, path)
            last_checkpoint_step = global_step
            print(f"full checkpoint ({reason}) saved to {path}", flush=True)
            return path

        if self.rank == 0:
            epochs = tqdm(range(start_epoch, self.train_cfg.num_epochs))
        else:
            epochs = range(start_epoch, self.train_cfg.num_epochs)

        for epoch in epochs:
            if max_steps is not None and global_step >= max_steps:
                break
            if isinstance(loss_fn, torch.nn.Module):
                loss_fn.train()
            if hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)
            if hasattr(self.train_loader.batch_sampler, "set_epoch"):
                self.train_loader.batch_sampler.set_epoch(epoch)
            if hasattr(self.train_loader.dataset, "set_epoch"):
                self.train_loader.dataset.set_epoch(epoch)
            if self.train_cfg.get("not_from_embeddings", False): # compute embeddings at each epoch
                model_components[0].eval()
                model_components[1].train()
            else:
                for component in model_components:
                    component.train()

            epoch_losses_dict = defaultdict(list)
            if self.rank == 0:
                start_time = datetime.datetime.now()

            optimizer.zero_grad(set_to_none=True)
            last_batch_index = None
            for batch_index, batch in enumerate(self.train_loader):
                if max_steps is not None and global_step >= max_steps:
                    break
                if epoch == start_epoch and batch_index < start_batch:
                    continue
                last_batch_index = batch_index
                i = global_step

                pred, loss_dict = self.step(batch, model_components, loss_fn, self.device, log=(i == 0 and epoch % 10 == 0))
                if i == 0:
                    distprint(f"train batch {i} pred: {pred[:5]}", local_rank=self.rank)
                    if 'label' in batch:
                        distprint(f"train batch {i} label: {batch['label'][:5]}", local_rank=self.rank)

                del (batch, pred)

                loss = loss_dict['loss'] / grad_accum_steps
                loss.backward()

                optimizer_boundary = should_step_optimizer(
                    batch_index, grad_accum_steps
                )
                if optimizer_boundary:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    # Set learning rate from schedule
                    if lr_scheduler is not None:
                        lr_scheduler.step()

                for loss_name, loss_value in loss_dict.items():
                    epoch_losses_dict[loss_name].append(loss_value.detach())

                if i == 0:
                    distprint(f"batch {i} loss: {loss_dict['loss'].detach().cpu()}", local_rank=self.rank)

                if (i + 1) % self.train_cfg.report_every == 0:
                    # Get current learning rate from schedule
                    distprint(f"step {i}", local_rank=self.rank)
                    current_lr = lr_scheduler.get_last_lr()[0] if lr_scheduler is not None else self.train_cfg.lr
                    other_metrics = {
                        'train/lr': current_lr,
                        'train/epoch': epoch,
                        'train/global_step': i + 1,
                    }
                    if self.device.type == "cuda":
                        other_metrics.update({
                            'system/cuda_memory_allocated_gib': torch.cuda.memory_allocated(self.device) / (1024 ** 3),
                            'system/cuda_memory_reserved_gib': torch.cuda.memory_reserved(self.device) / (1024 ** 3),
                            'system/cuda_peak_memory_allocated_gib': torch.cuda.max_memory_allocated(self.device) / (1024 ** 3),
                        })
                    report = gather_losses_and_report(epoch_losses_dict, other_metrics, self.rank, self.world_size, split='train', num_steps=self.train_cfg.report_every, dry_run=self.cfg.dry_run)
                    if self.rank == 0 and report is not None:
                        append_jsonl_metrics(metrics_path, report, event="train_report")
                    epoch_losses_dict = defaultdict(list)

                    if self.rank == 0:
                        elapsed_time = (datetime.datetime.now() - start_time).total_seconds() / 60
                        if i > 0 and not self.cfg.dry_run:
                            wandb.log({f'train/mins_per_{self.train_cfg.report_every}_steps': elapsed_time})
                        if i + 1 == self.train_cfg.report_every and epoch == 0:
                            # Calculate expected time to completion at first report
                            self.time_to_completion(start_time, i, steps)
                        start_time = datetime.datetime.now()
                
                global_step += 1
                save_every_steps = self.train_cfg.get("save_every_steps", None)
                periodic_save = save_every_steps is not None and (
                    global_step - last_checkpoint_step >= int(save_every_steps)
                )
                if optimizer_boundary and (periodic_save or self._checkpoint_requested):
                    reason = "preemption" if self._checkpoint_requested else "step"
                    save_full_checkpoint(epoch, batch_index + 1, reason)
                    self._checkpoint_requested = False
                    if self._terminate_after_checkpoint:
                        distprint(
                            "preemption checkpoint complete; exiting for requeue",
                            local_rank=self.rank,
                        )
                        return

                if (
                    self.train_cfg.get("steps", None) is not None
                    and batch_index + 1 >= int(self.train_cfg.steps)
                ):
                    break

            incomplete_accumulation = (
                last_batch_index is not None
                and (last_batch_index + 1) % grad_accum_steps != 0
            )
            if incomplete_accumulation:
                correction = incomplete_gradient_scale(
                    last_batch_index + 1, grad_accum_steps
                )
                for component in model_components:
                    for parameter in component.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if lr_scheduler is not None:
                    lr_scheduler.step()
                if self._checkpoint_requested:
                    save_full_checkpoint(epoch, last_batch_index + 1, "preemption")
                    self._checkpoint_requested = False
                    if self._terminate_after_checkpoint:
                        return

            for loss_name, loss_values in epoch_losses_dict.items():
                epoch_losses_dict[loss_name] = torch.stack(loss_values).mean().item()

            val_losses_dict = self.val(model_components, loss_fn, epoch)
            if val_losses_dict is not None:
                distprint(f"Epoch {epoch} val loss: {val_losses_dict['val/loss']}", local_rank=self.rank)
                if self.rank == 0:
                    append_jsonl_metrics(
                        metrics_path,
                        {**val_losses_dict, "val/global_step": global_step},
                        event="validation",
                    )

            start_batch = 0
            if (epoch + 1) % self.train_cfg.save_every == 0:
                save_full_checkpoint(epoch + 1, 0, "epoch")
                if self.rank == 0:
                    for component in model_components:
                        raw_component = unwrap_module(component)
                        torch.save(
                            raw_component.state_dict(),
                            out_path / f"{raw_component.__class__.__name__}_{epoch}.pth",
                        )

            if max_steps is not None and global_step >= max_steps:
                break

        save_full_checkpoint(self.train_cfg.num_epochs, 0, "final")
        distprint(f"all checkpoints saved to {out_path}", local_rank=self.rank)

    def step(self, batch, model_components, loss_fn, device, log=False):
        if 'context' in batch: # B C T H W
            ctx = batch['context'].to(device)
            if log:
                distprint(f"ctx shape before pad (b c t h w): {ctx.shape}", local_rank=self.rank)
            if ctx.shape[2] < 4:
                # pad time dimension to 16 frames to get shapes to work out
                ctx = F.pad(ctx, (0, 0, 0, 0, 0, 4 - ctx.shape[2]))
            batch['context'] = ctx
        else:
            ctx = batch['embeddings']
            del ctx

        if 'target' in batch:
            tgt = batch['target'].to(device)
            if tgt.shape[2] < 4:
                # pad time dimension to 16 frames to get shapes to work out
                tgt = F.pad(tgt, (0, 0, 0, 0, 0, 4 - tgt.shape[2]))
            batch['target'] = tgt
            del tgt

        pred, loss_dict = self.pred_fn(batch, model_components, loss_fn)

        if log:
            distprint(f"pred shape: {pred.shape}", local_rank=self.rank)
            if 'label' in batch:
                distprint(f"label: {batch['label']}", local_rank=self.rank)
        
        del batch

        return pred, loss_dict

    def pred_fn(self, batch, model_components, loss_fn):
        raise NotImplementedError("pred_fn must be implemented in subclass")

    def val(self, model_components, loss_fn, epoch):
        distprint(f"Loaded {len(self.val_loader)} validation batches, batch size {self.train_cfg.batch_size}", local_rank=self.rank)

        for component in model_components:
            component.eval()
        if isinstance(loss_fn, torch.nn.Module):
            loss_fn.eval()
        if hasattr(self.val_loader.sampler, "set_epoch"):
            self.val_loader.sampler.set_epoch(epoch)
        if hasattr(self.val_loader.dataset, "set_epoch"):
            self.val_loader.dataset.set_epoch(epoch)

        val_losses_dict = defaultdict(list)
        for i, batch in enumerate(self.val_loader):
            with torch.no_grad():
                pred, loss_dict = self.step(batch, model_components, loss_fn, self.device)
                if i == 0:
                    distprint(f"val batch {i} pred: {pred[:5]}", local_rank=self.rank)
                    if 'label' in batch:
                        distprint(f"val batch {i} label: {batch['label'][:5]}", local_rank=self.rank)
                for loss_name, loss_value in loss_dict.items():
                    val_losses_dict[loss_name].append(loss_value.detach())
                
                if (
                    self.train_cfg.get("val_steps", None) is not None
                    and i + 1 >= int(self.train_cfg.val_steps)
                ):
                    break
            del batch, pred

        empty_device_cache(self.device)
        gc.collect()

        val_losses_dict = gather_losses_and_report(val_losses_dict, {'val/epoch': epoch}, self.rank, self.world_size, split='val', dry_run=self.cfg.dry_run)

        return val_losses_dict

    def get_model_components(self):
        if self.cfg.model.objective == 'jepa':
            encoder, predictor, loss_fn = get_model_and_loss_cnn(
                self.cfg.model.dims,
                self.cfg.model.num_res_blocks,
                self.cfg.dataset.num_frames,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
                sim_coeff=self.train_cfg.sim_coeff,
                std_coeff=self.train_cfg.std_coeff,
                cov_coeff=self.train_cfg.cov_coeff,
                bcs_coeff=self.train_cfg.get("bcs_coeff", 1),
                num_slices=self.train_cfg.get("num_slices", 1024),
                loss_name=self.cfg.model.get("loss", "vicreg"),
                sigreg_t_min=self.train_cfg.get("sigreg_t_min", -4.0),
                sigreg_t_max=self.train_cfg.get("sigreg_t_max", 4.0),
                sigreg_t_points=self.train_cfg.get("sigreg_t_points", 17),
                sigreg_slice_chunk_size=self.train_cfg.get(
                    "sigreg_slice_chunk_size", 64
                ),
                sigreg_seed=self.train_cfg.get("sigreg_seed", 0),
                global_coeff=self.train_cfg.get("global_coeff", 0.0),
                local_coeff=self.train_cfg.get("local_coeff", 0.0),
                dynamic_coeff=self.train_cfg.get("dynamic_coeff", 0.0),
                dynamic_type=self.train_cfg.get("dynamic_type", "variance"),
                num_local_samples=self.train_cfg.get("num_local_samples", 1024),
                num_dynamic_samples=self.train_cfg.get(
                    "num_dynamic_samples", 1024
                ),
                dynamic_variance_gamma=self.train_cfg.get(
                    "dynamic_variance_gamma", 1.0
                ),
                sigreg_eps=self.train_cfg.get("sigreg_eps", 1e-4),
                svreg_coeff=self.train_cfg.get("svreg_coeff", 1.0),
                slow_coeff=self.train_cfg.get("slow_coeff", 1.0),
                fast_coeff=self.train_cfg.get("fast_coeff", 1.0),
                slow_fraction=self.train_cfg.get("slow_fraction", 0.25),
                flow_coeff=self.train_cfg.get("flow_coeff", 1.0),
                flow_scale=self.train_cfg.get("flow_scale", 1.0),
                velocity_start_channel=self.train_cfg.get(
                    "velocity_start_channel", 1
                ),
                innovation_coeff=self.train_cfg.get("innovation_coeff", 1.0),
                dual_head_dim=self.train_cfg.get("dual_head_dim", 64),
                trajectory_code_dim=self.train_cfg.get("trajectory_code_dim", 32),
                trajectory_group_size=self.train_cfg.get("trajectory_group_size", 4),
                site_vicreg_coeff=self.train_cfg.get("site_vicreg_coeff", 0.0),
                site_vicreg_scope=self.train_cfg.get(
                    "site_vicreg_scope", "prediction_target"
                ),
                site_vicreg_ramp_steps=self.train_cfg.get(
                    "site_vicreg_ramp_steps", 0
                ),
            )

            if 'encoder_path' in self.train_cfg and self.train_cfg.encoder_path is not None:
                distprint(f"loading encoder from {self.train_cfg.encoder_path}", local_rank=self.rank)
                state_dict = torch.load(self.train_cfg.encoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                encoder.load_state_dict(state_dict)
            if 'predictor_path' in self.train_cfg and self.train_cfg.predictor_path is not None:
                distprint(f"loading predictor from {self.train_cfg.predictor_path}", local_rank=self.rank)
                state_dict = torch.load(self.train_cfg.predictor_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                predictor.load_state_dict(state_dict)

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(f"num predictor parameters: {sum(p.numel() for p in predictor.parameters())}", local_rank=self.rank)
            distprint(summarize_convs(encoder), local_rank=self.rank)

            model_components = [encoder, predictor]

        elif self.cfg.model.objective == 'ae':
            encoder, decoder = get_autoencoder(
                self.cfg.model.dims,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
            )
            if 'encoder_path' in self.train_cfg and self.train_cfg.encoder_path is not None:
                state_dict = torch.load(self.train_cfg.encoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                encoder.load_state_dict(state_dict)
            if 'decoder_path' in self.train_cfg and self.train_cfg.decoder_path is not None:
                state_dict = torch.load(self.train_cfg.decoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                decoder.load_state_dict(state_dict)

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(f"num decoder parameters: {sum(p.numel() for p in decoder.parameters())}", local_rank=self.rank)

            model_components = [encoder, decoder]
            loss_fn = mae
        elif self.cfg.model.objective == 'supervised':
            encoder, _, _ = get_model_and_loss_cnn(
                self.cfg.model.dims,
                self.cfg.model.num_res_blocks,
                self.cfg.dataset.num_frames,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
            )
            metadata = get_dataset_metadata(self.cfg.dataset.name)
            head = AttentiveClassifier(
                embed_dim=self.cfg.model.dims[-1],
                num_classes=len(metadata.constant_scalar_names),
                num_heads=8,
            )

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(summarize_convs(encoder), local_rank=self.rank)

            model_components = [encoder, head]
            loss_fn = MSELoss() # add mse loss on params
        else:
            raise ValueError(f"Invalid model objective: {self.cfg.model.objective}")
        
        model_components = prepare_model_components(
            model_components,
            device=self.device,
            world_size=self.world_size,
        )

        if isinstance(loss_fn, torch.nn.Module):
            loss_fn = loss_fn.to(self.device)

        return model_components, loss_fn

    def time_to_completion(self, start_time, i, total_steps):
        steps_per_sec = (i + 1) / (datetime.datetime.now() - start_time).total_seconds()
        expected_sec = total_steps / steps_per_sec
        expected_time = datetime.timedelta(seconds=int(expected_sec))
        distprint(f"Expected time to completion: {expected_time}", local_rank=self.rank)
