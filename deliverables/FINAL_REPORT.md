# Hierarchical Anti-Collapse Regularization for Physical JEPA Representations

> Deadline draft. Replace every `TBD` with verified evidence. Smoke-test losses
> are not scientific results, and test metrics must not guide model selection.

## Abstract

We study label-free representation learning for active-matter dynamics with a
Joint-Embedding Predictive Architecture (JEPA). The encoder is trained without
the physical parameters alpha and zeta. We compare prediction-only training,
VICReg, the supplied legacy SIGReg implementation, corrected SIGReg, and a
hierarchical regularizer that separately constrains pooled, local, and dynamic
latent views. Under a matched 160-update, 224-resolution preliminary budget,
the best validation method is **TBD** with linear-probe mean MSE **TBD**. These
short fixed-budget results assess early representation quality rather than full
convergence.

## 1. Problem and constraints

- Train a JEPA from scratch on the fixed active-matter training split.
- Exclude alpha and zeta from representation learning.
- Freeze the encoder for downstream evaluation.
- Compare prediction-only, VICReg, and SIGReg under identical conditions.
- Export deterministic embeddings with dimension at most 1024.
- Select methods with validation only and reserve test evaluation until frozen.

## 2. Method

### 2.1 JEPA prediction objective

TBD: describe the context and target windows, encoder, predictor, and prediction
loss using the final implementation and notation.

### 2.2 Baselines

TBD: describe prediction-only, VICReg, legacy SIGReg, and corrected SIGReg.
Explain why legacy behavior is preserved instead of silently modified.

### 2.3 Hierarchical anti-collapse objective

TBD: define global pooled, local latent-site, and dynamic transition terms.
Coefficient 1 is an initial controlled setting, not a claimed optimum.

### 2.4 Relation to SVReg

SVReg floors variance along random latent projections and emphasizes smooth
latent geometry. Slow SVReg adds slow channels and a gated residual predictor
to preserve slowly changing content. Our method instead evaluates collapse at
global, local, and transition views of a spatiotemporal physics encoder. This
work appeared near the project deadline and is discussed as related work rather
than retroactively claimed as an evaluated baseline.

## 3. Experimental protocol

- Dataset: active_matter with fixed official splits and four-frame windows.
- Input resolution: 224 x 224.
- Architecture: identical encoder and predictor for all methods.
- Preliminary budget: seed 42, 160 optimizer updates, 20 validation batches.
- Embedding: deterministic mean over every latent site axis.
- Scorer: unchanged official `score.py`, in validation mode during selection.
- Infrastructure: one A100 per run and atomic checkpoints under scratch.

## 4. Results

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean | Runtime |
|---|---:|---:|---:|---:|---:|
| Prediction-only | TBD | TBD | TBD | TBD | TBD |
| VICReg | TBD | TBD | TBD | TBD | TBD |
| Legacy SIGReg | TBD | TBD | TBD | TBD | TBD |
| Corrected SIGReg | TBD | TBD | TBD | TBD | TBD |
| Hierarchical | TBD | TBD | TBD | TBD | TBD |

TBD: report every method, including negative results. Discuss the uncertainty
created by one seed and a short training budget.

## 5. Collapse diagnostics

TBD: effective rank, per-feature variance, covariance, embedding norm, and
spatial/transition diagnostics on a fixed label-free sample.

## 6. Reliability and reproducibility

TBD: commits, configs, seeds, job IDs, checkpoint hashes, artifact hashes,
Slurm restart histories, environment, and checkpoint-resume evidence.

## 7. Limitations and conclusion

- Preliminary experiments use one seed and a matched short compute budget.
- Coefficients were not exhaustively tuned.
- SVReg and Slow SVReg were not added after the experiment freeze.
- Test metrics are reported only after the selection rule is frozen.

TBD: write the final evidence-backed conclusion after validation scoring.
