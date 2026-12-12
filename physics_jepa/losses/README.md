# JEPA Loss Implementations

## Baselines

- `none`: scaled prediction MSE only.
- `vicreg`: behavior-preserving supplied VICReg implementation.
- `legacy_sigreg`: behavior-preserving supplied BCS path. It is intentionally limited to one process and reconstructs BCS on every call.

## Corrected SIGReg

`sigreg` applies the same statistical interpretation as the VICReg baseline:

```text
(B, C, T, H, W) -> (B*T*H*W, C)
```

It then:

1. samples normalized random directions in channel space;
2. uses the same directions for prediction and target branches;
3. compares projected empirical characteristic functions with `N(0,1)` using an Epps–Pulley-style integral;
4. averages the prediction and target discrepancies;
5. resamples directions on every forward call using advancing, state-dict-backed step state;
6. accumulates trigonometric statistics in float32;
7. chunks directions to bound memory; and
8. aggregates characteristic-function sums and sample counts correctly when DDP is initialized.

The integral uses the normalized standard-Gaussian weight
`exp(-t^2/2) / sqrt(2*pi)`. It intentionally omits the classical hypothesis
test's sample-count multiplier so the training penalty does not change scale
solely because different hierarchy levels contain different numbers of sites.
See [`docs/reference/MATH_AUDIT.md`](../../docs/reference/MATH_AUDIT.md) for
the fixed conventions.

The corrected objective is:

```text
loss = sim_coeff * prediction_mse + bcs_coeff * sigreg_loss
```

`bcs_coeff` is retained in configuration for compatibility, although it weights corrected SIGReg when `model.loss=sigreg`.

Corrected SIGReg does not claim that Gaussianity guarantees physical usefulness. Its downstream value must be evaluated with the frozen official linear and kNN regressions and with separate collapse diagnostics.

## Hierarchical SIGReg

`hierarchical_sigreg` separates anti-collapse pressure into global, local, and
dynamic terms. Global SIGReg operates on spatially and temporally pooled
embeddings `(B, C)`. Local SIGReg operates on a bounded sample of latent sites
`(N, C)`. The dynamic term operates on context-to-target-window latent changes:
`prediction - context` and `target - context`.

The transition definition is intentional. The baseline encoder reduces its
final temporal dimension to one, so adjacent-time differencing at that layer
would be undefined. Each term is independently controlled by `global_coeff`,
`local_coeff`, and `dynamic_coeff`; all default to zero to preserve baseline
behavior. See `configs/ablations/README.md` for reproducible comparisons.
