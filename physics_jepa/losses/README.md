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

The corrected objective is:

```text
loss = sim_coeff * prediction_mse + bcs_coeff * sigreg_loss
```

`bcs_coeff` is retained in configuration for compatibility, although it weights corrected SIGReg when `model.loss=sigreg`.

Corrected SIGReg does not claim that Gaussianity guarantees physical usefulness. Its downstream value must be evaluated with the frozen official linear and kNN regressions and with separate collapse diagnostics.
