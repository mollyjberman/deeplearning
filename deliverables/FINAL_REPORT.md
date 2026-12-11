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
hierarchical SIGReg gives the lowest validation linear-probe mean MSE,
**0.2283**, compared with **0.3063** for the strongest required baseline,
VICReg. However, pooled embedding diagnostics show a centered participation
ratio of only **1.032** for hierarchical SIGReg versus **3.194** for VICReg.
These short fixed-budget results assess early representation quality rather
than full convergence and show that parameter accessibility and dimensional
non-collapse are distinct.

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
- Scheduler caveat: the preliminary configuration requested two warmup epochs
  while running for one 160-update epoch. Warmup was clamped to all 160
  updates, so these experiments are fair matched screens but never entered the
  cosine-decay phase and must not be described as converged training.
- Embedding: deterministic mean over every latent site axis.
- Scorer: unchanged official `score.py`, in validation mode during selection.
- Infrastructure: one A100 per run and atomic checkpoints under scratch.

## 4. Results

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean | Runtime |
|---|---:|---:|---:|---:|---:|
| Prediction-only | 0.1440 | 0.5194 | 0.3317 | 0.4559 | 00:03:04 |
| VICReg | 0.1371 | 0.4756 | 0.3063 | 0.3314 | 00:03:03 |
| Legacy SIGReg | 0.1335 | 0.4848 | 0.3091 | 0.4591 | 00:02:57 |
| Corrected SIGReg | 0.1341 | 0.5074 | 0.3207 | 0.4620 | 00:03:03 |
| Hierarchical | **0.0704** | **0.3861** | **0.2283** | 0.5063 | 00:03:22 |

Hierarchical SIGReg improves linear mean MSE by 25.5% relative to VICReg, but
VICReg gives substantially lower kNN mean MSE (0.3314 versus 0.5063). All
values are single-seed, short-budget validation results and are not evidence
of convergence or seed-level statistical significance.

Among five exploratory variants, slow-fast 0.1 nearly matches hierarchical
linear MSE (0.2348 versus 0.2283) but retains a centered participation ratio of
only 1.040. Innovation-noisy gives a weaker linear MSE of 0.2556 but the
healthiest centered geometry among research variants, with participation ratio
2.143. Flow-aligned performs worst on both probes. These results motivate a
hybrid that combines global VICReg with local SIGReg and a transition variance
floor.

## 5. Collapse diagnostics

Globally pooled validation embeddings reveal different failure modes.
Prediction-only and both SIGReg implementations have mean coordinate standard
deviation near 0.0001. Hierarchical SIGReg raises mean standard deviation to
0.06920 and RankMe to 4.920, but its centered participation ratio is 1.032 and
its covariance off-diagonal ratio is 0.995, indicating that most centered
variation occupies approximately one dominant direction. VICReg gives RankMe
11.491, participation ratio 3.194, mean standard deviation 0.15157, and an
off-diagonal ratio of 0.977. Thus hierarchical SIGReg makes the physical
parameters more linearly accessible without producing the healthiest global
geometry. Unpooled spatial and transition diagnostics remain necessary before
making claims about local or dynamic collapse.

## 6. Reliability and reproducibility

TBD: commits, configs, seeds, job IDs, checkpoint hashes, artifact hashes,
Slurm restart histories, environment, and checkpoint-resume evidence.

## 7. Limitations and conclusion

- Preliminary experiments use one seed and a matched short compute budget.
- The 160-update screens are warmup-only. Confirmation runs therefore restart
  from scratch for 5,000 updates with 100 explicit warmup updates rather than
  resuming scheduler-incompatible pilot checkpoints.
- Coefficients were not exhaustively tuned.
- Research variants remain exploratory until matched scoring and diagnostics
  complete; they do not retroactively alter the required baseline comparison.
- Test metrics are reported only after the selection rule is frozen.

TBD: write the final evidence-backed conclusion after validation scoring.

## Statement of Contributions

Molly Berman independently designed the project direction, made experimental
decisions, implemented and tested the criteria, ran the NYU Burst experiments,
and interpreted the results.

## Use of LLM Tools

OpenAI Codex assisted with code review, debugging, test-writing, experiment
orchestration, documentation drafting, and analysis organization. Molly Berman
reviewed the changes, executed the experiments, verified numerical statements
against saved outputs, and is responsible for the final claims and references.
No LLM output or synthetic data was used as representation-training data.
