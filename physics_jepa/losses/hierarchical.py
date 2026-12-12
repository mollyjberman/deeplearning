"""Hierarchical global, local, and transition-aware anti-collapse loss."""

import torch
import torch.nn.functional as F
from torch import nn

from .sigreg import SIGRegLoss
from .vicreg import vicreg_loss


class HierarchicalSIGRegLoss(nn.Module):
    """Regularize complementary distributions of a physical JEPA latent map.

    The final baseline encoder has no usable adjacent-time axis, so the dynamic
    term acts on the transition between encoded context and target windows:
    ``target - context`` and ``prediction - context``.
    """

    SUPPORTED_DYNAMIC_TYPES = ("variance", "sigreg")
    SUPPORTED_GLOBAL_TYPES = ("sigreg", "vicreg")

    def __init__(
        self,
        sim_coeff=1.0,
        global_coeff=0.0,
        local_coeff=0.0,
        dynamic_coeff=0.0,
        dynamic_type="variance",
        global_type="sigreg",
        global_std_coeff=1.0,
        global_cov_coeff=1.0,
        num_slices=64,
        num_local_samples=1024,
        num_dynamic_samples=1024,
        t_min=-4.0,
        t_max=4.0,
        t_points=17,
        slice_chunk_size=64,
        variance_gamma=1.0,
        eps=1e-4,
        base_seed=0,
        site_vicreg_coeff=0.0,
        site_vicreg_std_coeff=40.0,
        site_vicreg_cov_coeff=2.0,
        site_vicreg_scope="prediction_target",
        site_vicreg_ramp_steps=0,
    ):
        super().__init__()
        if dynamic_type not in self.SUPPORTED_DYNAMIC_TYPES:
            choices = ", ".join(self.SUPPORTED_DYNAMIC_TYPES)
            raise ValueError(
                f"Unknown dynamic_type {dynamic_type!r}; expected one of {choices}"
            )
        if global_type not in self.SUPPORTED_GLOBAL_TYPES:
            choices = ", ".join(self.SUPPORTED_GLOBAL_TYPES)
            raise ValueError(
                f"Unknown global_type {global_type!r}; expected one of {choices}"
            )
        if int(num_local_samples) <= 0:
            raise ValueError("num_local_samples must be positive")
        if int(num_dynamic_samples) <= 0:
            raise ValueError("num_dynamic_samples must be positive")
        if float(variance_gamma) < 0:
            raise ValueError("variance_gamma must be nonnegative")
        if float(eps) <= 0:
            raise ValueError("eps must be positive")
        for name, value in (
            ("global_coeff", global_coeff),
            ("local_coeff", local_coeff),
            ("dynamic_coeff", dynamic_coeff),
        ):
            if float(value) < 0:
                raise ValueError(f"{name} must be nonnegative")

        self.sim_coeff = float(sim_coeff)
        self.global_coeff = float(global_coeff)
        self.local_coeff = float(local_coeff)
        self.dynamic_coeff = float(dynamic_coeff)
        self.dynamic_type = str(dynamic_type)
        self.global_type = str(global_type)
        self.global_std_coeff = float(global_std_coeff)
        self.global_cov_coeff = float(global_cov_coeff)
        self.num_local_samples = int(num_local_samples)
        self.num_dynamic_samples = int(num_dynamic_samples)
        self.variance_gamma = float(variance_gamma)
        self.eps = float(eps)
        self.base_seed = int(base_seed)
        self.site_vicreg_coeff = float(site_vicreg_coeff)
        self.site_vicreg_std_coeff = float(site_vicreg_std_coeff)
        self.site_vicreg_cov_coeff = float(site_vicreg_cov_coeff)
        if site_vicreg_scope not in {"prediction_target", "context_target"}:
            raise ValueError(
                "site_vicreg_scope must be 'prediction_target' or 'context_target'"
            )
        self.site_vicreg_scope = str(site_vicreg_scope)
        self.site_vicreg_ramp_steps = int(site_vicreg_ramp_steps)
        if self.site_vicreg_coeff < 0:
            raise ValueError("site_vicreg_coeff must be nonnegative")
        if self.site_vicreg_ramp_steps < 0:
            raise ValueError("site_vicreg_ramp_steps must be nonnegative")

        sigreg_kwargs = {
            "sim_coeff": 0.0,
            "sigreg_coeff": 1.0,
            "num_slices": num_slices,
            "t_min": t_min,
            "t_max": t_max,
            "t_points": t_points,
            "slice_chunk_size": slice_chunk_size,
        }
        self.global_sigreg = SIGRegLoss(
            **sigreg_kwargs,
            base_seed=self.base_seed + 10_000,
        )
        self.local_sigreg = SIGRegLoss(
            **sigreg_kwargs,
            base_seed=self.base_seed + 20_000,
        )
        self.dynamic_sigreg = SIGRegLoss(
            **sigreg_kwargs,
            base_seed=self.base_seed + 30_000,
        )
        self.register_buffer("sampling_step", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _validate_latents(prediction, target, context=None):
        if prediction.ndim != 5 or target.ndim != 5:
            raise ValueError("prediction and target must be (B, C, T, H, W)")
        if prediction.shape != target.shape:
            raise ValueError(
                "prediction and target shapes must match, got "
                f"{tuple(prediction.shape)} and {tuple(target.shape)}"
            )
        if context is not None and context.shape != target.shape:
            raise ValueError(
                "context and target shapes must match, got "
                f"{tuple(context.shape)} and {tuple(target.shape)}"
            )

    @staticmethod
    def _global_pool(embedding):
        return embedding.mean(dim=(2, 3, 4))

    @staticmethod
    def _flatten_sites(embedding):
        return embedding.permute(0, 2, 3, 4, 1).reshape(
            -1, embedding.shape[1]
        )

    def _sample_indices(self, n_rows, max_samples, device, seed_offset):
        n_selected = min(int(n_rows), int(max_samples))
        if n_selected == n_rows:
            return torch.arange(n_rows, device=device)
        # CPU sampling is portable to MPS and preserves one cross-device
        # deterministic index stream.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            self.base_seed
            + int(self.sampling_step.item())
            + int(seed_offset)
        )
        return torch.randperm(n_rows, generator=generator)[:n_selected].to(device)

    def _local_distribution(self, prediction, target):
        prediction_sites = self._flatten_sites(prediction)
        target_sites = self._flatten_sites(target)
        indices = self._sample_indices(
            prediction_sites.shape[0],
            self.num_local_samples,
            prediction_sites.device,
            seed_offset=40_000,
        )
        return self.local_sigreg.two_branch_distribution_loss(
            prediction_sites[indices],
            target_sites[indices],
        )

    def _site_vicreg(self, prediction, target):
        prediction_sites = self._flatten_sites(prediction)
        target_sites = self._flatten_sites(target)
        indices = self._sample_indices(
            prediction_sites.shape[0], self.num_local_samples,
            prediction_sites.device, seed_offset=60_000,
        )
        return vicreg_loss(
            prediction_sites[indices], target_sites[indices],
            sim_coeff=0.0,
            std_coeff=self.site_vicreg_std_coeff,
            cov_coeff=self.site_vicreg_cov_coeff,
            num_groups=1,
            fp32_stats=True,
        )

    def _transition_samples(self, prediction, target, context):
        prediction_delta = self._flatten_sites(prediction - context)
        target_delta = self._flatten_sites(target - context)
        indices = self._sample_indices(
            target_delta.shape[0],
            self.num_dynamic_samples,
            target_delta.device,
            seed_offset=50_000,
        )
        return prediction_delta[indices], target_delta[indices]

    def _dynamic_variance_loss(self, prediction_delta, target_delta):
        losses = []
        for delta in (prediction_delta, target_delta):
            std = torch.sqrt(
                delta.float().var(dim=0, unbiased=False) + self.eps
            )
            losses.append(F.relu(self.variance_gamma - std).mean())
        return (losses[0] + losses[1]) / 2

    def forward(self, prediction, target, context=None):
        self._validate_latents(prediction, target, context)
        if self.dynamic_coeff > 0 and context is None:
            raise ValueError(
                "context embeddings are required when dynamic_coeff is positive"
            )
        if (
            self.site_vicreg_coeff > 0
            and self.site_vicreg_scope == "context_target"
            and context is None
        ):
            raise ValueError(
                "context embeddings are required for context_target Site-VICReg"
            )

        prediction_loss = F.mse_loss(prediction, target)
        zero = prediction_loss.new_zeros(())
        global_loss = zero
        local_loss = zero
        dynamic_loss = zero
        site_vicreg_loss = zero
        metrics = {}

        if self.global_coeff > 0:
            global_prediction_values = self._global_pool(prediction)
            global_target_values = self._global_pool(target)
            if self.global_type == "sigreg":
                global_values = self.global_sigreg.two_branch_distribution_loss(
                    global_prediction_values,
                    global_target_values,
                )
                global_loss, global_prediction, global_target = global_values
                metrics.update(
                    global_prediction_loss=global_prediction,
                    global_target_loss=global_target,
                )
            else:
                global_values = vicreg_loss(
                    global_prediction_values,
                    global_target_values,
                    sim_coeff=0.0,
                    std_coeff=self.global_std_coeff,
                    cov_coeff=self.global_cov_coeff,
                    num_groups=1,
                    fp32_stats=True,
                )
                global_loss = global_values[0]
                metrics.update(
                    global_std_loss=global_values[2],
                    global_cov_loss=global_values[3],
                )

        if self.local_coeff > 0:
            local_values = self._local_distribution(prediction, target)
            local_loss, local_prediction, local_target = local_values
            metrics.update(
                local_prediction_loss=local_prediction,
                local_target_loss=local_target,
            )

        if self.dynamic_coeff > 0:
            prediction_delta, target_delta = self._transition_samples(
                prediction,
                target,
                context,
            )
            if self.dynamic_type == "variance":
                dynamic_loss = self._dynamic_variance_loss(
                    prediction_delta,
                    target_delta,
                )
            else:
                dynamic_values = (
                    self.dynamic_sigreg.two_branch_distribution_loss(
                        prediction_delta,
                        target_delta,
                    )
                )
                dynamic_loss, dynamic_prediction, dynamic_target = dynamic_values
                metrics.update(
                    dynamic_prediction_loss=dynamic_prediction,
                    dynamic_target_loss=dynamic_target,
                )

        if self.site_vicreg_coeff > 0:
            site_first = (
                context
                if self.site_vicreg_scope == "context_target"
                else prediction
            )
            site_values = self._site_vicreg(site_first, target)
            site_vicreg_loss = site_values[0]
            metrics.update(
                site_vicreg_std_loss=site_values[2],
                site_vicreg_cov_loss=site_values[3],
            )

        # Keep evaluation observational so validation cadence cannot change
        # the site samples used by later training updates.
        if self.training and (
            self.local_coeff > 0
            or self.dynamic_coeff > 0
            or self.site_vicreg_coeff > 0
        ):
            self.sampling_step.add_(1)

        effective_site_coeff = self.site_vicreg_coeff
        if self.site_vicreg_ramp_steps > 0:
            ramp_fraction = min(
                1.0,
                float(self.sampling_step.item())
                / float(self.site_vicreg_ramp_steps),
            )
            effective_site_coeff *= ramp_fraction

        anticollapse_loss = (
            self.global_coeff * global_loss
            + self.local_coeff * local_loss
            + self.dynamic_coeff * dynamic_loss
            + effective_site_coeff * site_vicreg_loss
        )
        total_loss = self.sim_coeff * prediction_loss + anticollapse_loss

        return {
            "loss": total_loss,
            "repr_loss": prediction_loss,
            "anticollapse_loss": anticollapse_loss,
            "global_loss": global_loss,
            "local_loss": local_loss,
            "dynamic_loss": dynamic_loss,
            "site_vicreg_loss": site_vicreg_loss,
            "site_vicreg_effective_coeff": prediction_loss.new_tensor(
                effective_site_coeff
            ),
            **metrics,
        }
