# Baseline Loss Modes

The JEPA loss is selected explicitly with `model.loss`.

| Value | Behavior |
|---|---|
| `none` | Prediction MSE only; no anti-collapse term |
| `vicreg` | Supplied VICReg behavior (default) |
| `legacy_sigreg` | Supplied BCS/SIGReg call pattern preserved exactly |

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
```

Corrected `sigreg` and the proposed `hierarchical_sigreg` modes are intentionally not registered yet. They will be added only after Step 3 tests document the baseline failures and Step 4 implements corrected behavior.
