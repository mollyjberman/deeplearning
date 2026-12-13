# Mathematical audit

This note fixes the mathematical conventions used by the implementation. It
distinguishes preserved baseline behavior from corrected and proposed methods.

## Prediction objective

For prediction and target latent tensors with identical shape,

```text
L_pred = mean((prediction - target)^2).
```

The supplied architecture uses one shared encoder for context and target. This
is preserved for baseline comparability. An EMA stop-gradient target encoder is
a future architecture ablation, not part of the current loss comparison.

## Corrected sliced Gaussian regularizer

Latent sites are samples and channels are features:

```text
(B, C, T, H, W) -> (B*T*H*W, C).
```

For each unit direction `u`, the empirical characteristic function is

```text
phi_hat(t) = mean_j exp(i * t * u^T z_j),
```

and the standard-normal target is `phi_0(t) = exp(-t^2/2)`. The implemented
discrepancy is

```text
integral |phi_hat(t) - phi_0(t)|^2 * phi_0(t)/sqrt(2*pi) dt.
```

This is the normalized Gaussian-weighted Epps–Pulley-style integral. The
classical hypothesis-test statistic multiplies the integral by sample count;
the training regularizer intentionally does not. Omitting that multiplier
makes its coefficient independent of whether a term uses a global batch or a
larger set of local sites. It therefore measures match to a fixed `N(0,1)`, not
normality up to arbitrary mean and variance.

## Hierarchical objective

```text
L = sim_coeff * L_pred
  + global_coeff  * R_global
  + local_coeff   * R_local
  + dynamic_coeff * R_dynamic.
```

- `R_global` acts on `(B, C)` vectors pooled over `(T, H, W)`.
- `R_local` acts on a bounded, shared-index sample of `(B*T*H*W, C)` sites.
- The final encoder has temporal length one, so `R_dynamic` acts on encoded
  window transitions: `prediction - context` and `target - context`.

The variance dynamic term is the mean over branches and channels of

```text
max(0, gamma - sqrt(Var(delta) + eps)).
```

All production jobs currently use one GPU. The corrected SIGReg statistic has
global distributed aggregation, while the variance dynamic term should be
extended with distributed moments before any multi-GPU scientific run.

The active-matter baseline injects independent noise into context and target
windows. Consequently, a transition statistic on `target - context` contains
both physical change and augmentation noise. Dynamic-term conclusions must
therefore be supported by a matched `noise_std=0` sensitivity run; otherwise
the term cannot be interpreted as isolating physical dynamics.

Random-projection and site-sampling counters advance only in training mode.
Validation is observational and cannot change later training projections.

## Rank and spectrum diagnostics

The diagnostics intentionally report different spectra for different
questions:

- `singular_values`: singular values of the raw embedding matrix `Z`;
- `effective_rank_rankme`: `exp(H(p))`, where
  `p_i = sigma_i(Z) / sum_j sigma_j(Z)`;
- `covariance_singular_values`: singular values of centered `Z`;
- `participation_ratio`: `(sum lambda_i)^2 / sum lambda_i^2`, where `lambda_i`
  are centered covariance eigenvalues.

RankMe must not center `Z`; doing so computes a different statistic. Covariance
diagnostics must center it.

## Gradient accumulation and learning-rate schedule

If an epoch contains `M` microbatches and gradients are accumulated over `G`
microbatches, with a partial window flushed at every epoch boundary, then

```text
updates_per_epoch = ceil(M / G)
total_updates = num_epochs * updates_per_epoch.
```

It is generally incorrect to use `ceil(num_epochs * M / G)` because partial
windows do not carry across epoch boundaries. The final partial window is
rescaled by `G / (M mod G)` so its gradient is an average rather than an
underweighted sum. The scheduler applies schedule entry zero to optimizer
update zero, including the configured warmup learning rate.

## Preserved VICReg baseline

The supplied VICReg implementation is retained exactly and tested against a
frozen reference. Any corrected VICReg variant must receive a new method name;
it must not silently replace the course baseline.
