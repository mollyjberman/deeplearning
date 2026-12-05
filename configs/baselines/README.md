# Baseline Loss Modes

The JEPA loss is selected explicitly with `model.loss`.

| Value | Behavior |
|---|---|
| `none` | Prediction MSE only; no anti-collapse term |
| `vicreg` | Supplied VICReg behavior (default) |
| `legacy_sigreg` | Supplied BCS/SIGReg call pattern preserved exactly |
| `sigreg` | Corrected site-wise SIGReg with resampled projections |

`gaussian_matching` remains a backward-compatible alias for `legacy_sigreg`.

Example commands:

```bash
python -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  model.loss=none

python -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  model.loss=vicreg

python -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  model.loss=legacy_sigreg

python -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  model.loss=sigreg
```

The proposed `hierarchical_sigreg` mode is intentionally not registered yet. It will be added only after corrected SIGReg passes its Step 4 tests.
