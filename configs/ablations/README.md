# Hierarchical anti-collapse ablations

The final convolutional encoder emits a latent tensor shaped `(B, C, 1, H, W)`.
This project therefore uses three complementary anti-collapse views:

- **global** pools `(T, H, W)` and regularizes the resulting `(B, C)` samples;
- **local** treats a bounded sample of latent sites as `(N, C)` samples;
- **dynamic** regularizes context-to-target-window changes because the final
  latent has no adjacent temporal positions left to difference.

Run these as Hydra overrides on `configs/train_activematter_fall26.yaml`. Keep all
other settings and seeds fixed when comparing rows.

```bash
# Global only
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.global_coeff=1

# Local only
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.local_coeff=1

# Global + local
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.global_coeff=1 train.local_coeff=1

# Global + transition variance
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.global_coeff=1 train.dynamic_coeff=1

# Full hierarchy
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.global_coeff=1 train.local_coeff=1 \
  train.dynamic_coeff=1

# Full hierarchy with SIGReg rather than a variance floor on transitions
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
  model.loss=hierarchical_sigreg train.global_coeff=1 train.local_coeff=1 \
  train.dynamic_coeff=1 train.dynamic_type=sigreg
```

The coefficient value `1` is an initial controlled baseline, not a claimed
optimum. Compare both downstream score and collapse diagnostics before tuning.
