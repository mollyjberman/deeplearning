# Implementation Plan

> Historical engineering plan retained for provenance. Many numbered steps are
> complete or superseded. Current operations live in `scripts/README.md` and
> `docs/reference/NYU_PIPELINE.md`.

## Active-Matter JEPA Anti-Collapse Project

This document turns
[`BEST_POSSIBLE_ASSIGNMENT_PLAN.md`](BEST_POSSIBLE_ASSIGNMENT_PLAN.md) into an
ordered engineering plan for the current repository. It describes what to
build and verify before expensive NYU Burst runs. It does not authorize using
labels during representation learning or changing the fixed data, splits, or
official evaluation. It is retained as planning history; active status is
tracked in `deliverables/` and the runtime manifests.

## 1. Target implementation

Implement and compare four canonical training modes on the same JEPA:

1. `none`: prediction loss only.
2. `vicreg`: the supplied VICReg baseline.
3. `sigreg`: a corrected, persistent SIGReg baseline.
4. `hierarchical_sigreg`: global SIGReg plus optional local and temporal terms.

The proposed loss is

\[
L = L_{pred} + \lambda_G R_G + \lambda_L R_L + \lambda_D R_D.
\]

- `R_G`: SIGReg over one pooled vector per simulation window.
- `R_L`: SIGReg over sampled latent sites, with channels as features.
- `R_D`: variance or SIGReg penalty over adjacent latent-time differences.

All components must return named scalar metrics for logging and ablation.

## 2. Preserve the original baseline

Before editing behavior:

- create a Git branch for the implementation;
- record the current commit;
- keep the existing `BCS` and `vicreg_loss_bcs` code available as `legacy_sigreg` until its behavior is reproduced;
- never silently relabel corrected behavior as the original baseline;
- keep `score.py` unchanged.

Suggested branch:

```bash
git switch -c feature/hierarchical-anticollapse
```

The original implementation currently creates `BCS` inside every loss call and flattens each full latent video into one feature vector. Tests should demonstrate the consequences before replacing it.

## 3. Proposed repository layout

Add the following files gradually:

```text
physics_jepa/
  losses/
    __init__.py
    common.py
    vicreg.py
    sigreg.py
    hierarchical.py
  diagnostics.py
scripts/
  extract_embeddings.py
  diagnose_embeddings.py
  score_embeddings.sh
configs/
  baselines/
    none.yaml
    vicreg.yaml
    legacy_sigreg.yaml
    sigreg.yaml
  ablations/
    global.yaml
    local.yaml
    global_local.yaml
    global_dynamic.yaml
    global_local_dynamic.yaml
tests/
  test_losses.py
  test_loss_factory.py
  test_embedding_export.py
jobs/
  train.slurm
  extract.slurm
ENV.md
```

Avoid a large one-shot refactor. First add tested loss modules, then connect them to the trainer.

## 4. Loss API

### 4.1 Common interface

Each anti-collapse loss should be an `nn.Module` with a forward signature such as:

```python
def forward(
    self,
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, torch.Tensor]:
    ...
```

Inputs use the canonical shape:

```text
B x C x T x H x W
```

Return at least:

```python
{
    "loss": total_loss,
    "prediction_loss": prediction_loss,
    "anticollapse_loss": anticollapse_loss,
}
```

Hierarchical loss additionally returns:

```python
{
    "global_loss": global_loss,
    "local_loss": local_loss,
    "dynamic_loss": dynamic_loss,
}
```

Never return Python floats for trainable quantities. Every reported loss should be a finite scalar tensor on the input device.

### 4.2 Loss factory

Create one factory rather than conditional logic spread across the trainer:

```python
def build_jepa_loss(cfg) -> nn.Module:
    name = cfg.model.loss
    if name == "none": ...
    elif name == "vicreg": ...
    elif name == "legacy_sigreg": ...
    elif name == "sigreg": ...
    elif name == "hierarchical_sigreg": ...
    else:
        raise ValueError(...)
```

The loss object must be created once during model construction and retained for the whole run. This is necessary for buffers, distributed wrapping, reproducible random state, and step tracking.

## 5. Correct SIGReg implementation

### 5.1 Epps–Pulley statistic

Given samples `z` with shape `N x D`:

1. Draw `K` random directions with shape `D x K`.
2. Normalize every direction to unit length.
3. Compute projected samples `p = z @ directions`, shape `N x K`.
4. Compare each empirical characteristic function with that of `N(0,1)`.
5. Integrate the weighted squared difference over a fixed `t` grid.
6. Average across directions.

Compute statistics in `float32` even under mixed precision. Avoid constructing complex tensors larger than necessary; cosine and sine components can express the empirical characteristic function:

```python
real = torch.cos(p[..., None] * t).mean(dim=0)
imag = torch.sin(p[..., None] * t).mean(dim=0)
target = torch.exp(-0.5 * t.square())
error = (real - target).square() + imag.square()
```

Use a registered buffer for the `t` grid. Resample projection directions on every forward pass during training. For held-out diagnostics, use a separate fixed seed and projection set.

### 5.2 Distributed behavior

If multi-GPU training is introduced, matching only locally computed empirical characteristic functions is not identical to matching the global batch. Implement and test one documented policy:

- all-reduce the sums of cosine, sine, and sample counts before constructing the statistic; or
- explicitly define SIGReg as a per-rank regularizer and keep that policy identical across methods.

Global aggregation is preferable. Do not average already nonlinear per-rank test statistics and assume it equals the global statistic.

### 5.3 Randomness

Use run-level seeding, but do not reset a generator to the same seed inside every forward call. Acceptable patterns are:

- use the device's normal seeded RNG; or
- maintain a persistent `torch.Generator` whose state advances.

Save any required step/generator state in checkpoints so resumed runs follow the documented reproducibility policy.

## 6. Tensor transformations

The sample and feature axes are part of the method and must be explicit.

### 6.1 Prediction loss

```python
prediction_loss = F.mse_loss(prediction, target)
```

This is calculated on the full latent tensors.

### 6.2 Global embeddings

```python
global_prediction = prediction.mean(dim=(2, 3, 4))  # B x C
global_target = target.mean(dim=(2, 3, 4))          # B x C
```

Apply SIGReg separately to prediction and target, then average the two statistics. This mirrors the branch-separate logic of VICReg and prevents one branch from masking collapse in the other.

Potential issue: training batch size is only 8, which is small for distribution testing. Possible solutions must be treated as ablations, not silently mixed:

- use only target and prediction samples jointly if theoretically justified;
- gather samples across distributed ranks;
- maintain a stop-gradient queue of prior samples;
- use multiple pooled regions per sample.

The initial implementation should avoid a queue because it adds state and distribution lag. Start with global plus local samples.

### 6.3 Local embeddings

Transform:

```python
local = rearrange(z, "b c t h w -> (b t h w) c")
```

Then sample at most `num_local_samples` rows without replacement. Use the same sampled site indices for prediction and target so method comparisons remain aligned.

Do not flatten to `B x (C*T*H*W)`: this changes the feature dimension with resolution and asks SIGReg to Gaussianize an entire video rather than the latent channel distribution.

### 6.4 Dynamic embeddings

```python
delta = z[:, :, 1:] - z[:, :, :-1]                  # B x C x (T-1) x H x W
dynamic = rearrange(delta, "b c t h w -> (b t h w) c")
```

Subsample with the same bounded-memory mechanism as the local term.

Begin with a per-channel variance floor:

```python
std = torch.sqrt(dynamic.float().var(dim=0, unbiased=False) + eps)
dynamic_loss = F.relu(dynamic_gamma - std).mean()
```

Then ablate this against dynamic SIGReg. The variance version makes the narrowest claim: dynamics must remain present. SIGReg makes the stronger claim that their distribution should be isotropic Gaussian.

## 7. Configuration schema

Extend the YAML configuration explicitly:

```yaml
model:
  objective: jepa
  loss: hierarchical_sigreg

loss:
  prediction_coeff: 2.0
  global_coeff: 0.1
  local_coeff: 0.1
  dynamic_coeff: 0.1
  dynamic_type: variance       # variance | sigreg
  num_slices: 64
  num_local_samples: 1024
  num_dynamic_samples: 1024
  t_min: -4.0
  t_max: 4.0
  t_points: 17
  variance_gamma: 1.0
  eps: 1.0e-4
```

These are starting values, not final hyperparameters. Log the resolved configuration and raw component magnitudes. Coefficients should balance scale without concealing unstable components.

Every run also records:

```yaml
experiment:
  seed: 0
  name: hsig-global-local-dynamic-seed0
  tags: [active_matter, hierarchical_sigreg]
```

Reject unknown loss names and invalid values early. Assert positive slice/sample counts and valid temporal length for the dynamic term.

## 8. Trainer integration

Modify trainer construction so that:

1. encoder and predictor are created as before;
2. `build_jepa_loss(cfg)` creates the persistent loss module once;
3. the module is moved to the correct device;
4. all named loss components are logged;
5. checkpoints contain encoder, predictor, optimizer, scheduler, epoch, global step, configuration, and RNG states;
6. resume restores all of the above;
7. training labels remain inaccessible to the loss.

Check the current DDP loop carefully. Rebinding a loop variable such as `component = DDP(...)` does not update entries already stored in `model_components`. If multi-GPU is used, construct the wrapped list explicitly and test it.

Recommended checkpoint structure:

```python
{
    "encoder": encoder.state_dict(),
    "predictor": predictor.state_dict(),
    "loss_module": loss_module.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "epoch": epoch,
    "global_step": global_step,
    "config": OmegaConf.to_container(cfg, resolve=True),
    "rng": {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    },
}
```

Save atomically: write a temporary checkpoint in the same directory and rename after success.

## 9. Unit and integration tests

### 9.1 Loss tests

Status: implemented. CUDA-specific checks skip explicitly when CUDA is not
available locally and run on Burst during the smoke stage.

For each loss, test CPU and CUDA where available:

- output is scalar and finite;
- gradients exist and are finite;
- constant embeddings receive more penalty than Gaussian embeddings;
- duplicated channels raise VICReg covariance penalty;
- shifted/scaled Gaussian samples raise SIGReg penalty;
- low-rank samples raise SIGReg or spectral diagnostic;
- consecutive SIGReg forwards use different projection directions;
- a reset seed reproduces a complete sequence of directions;
- mixed-precision inputs produce finite float32 statistics;
- local subsampling is bounded and reproducible;
- dynamic loss is near zero only when temporal variance exceeds its target;
- coefficients set to zero remove the corresponding gradient contribution.

Use sufficiently large synthetic `N` for distributional tests so random variation does not make tests flaky. Set tolerances and seeds explicitly.

### 9.2 Factory tests

Status: implemented for every documented loss, legacy alias behavior, invalid
names, coefficient propagation, and hierarchical parameter validation.

- every documented loss name builds the correct class;
- invalid names fail with an informative error;
- all required configuration values are validated;
- legacy and corrected SIGReg are distinct selections.

### 9.3 Checkpoint test

Status: implemented, including model, loss-module, optimizer, scheduler, and
RNG continuation.

Run several optimizer steps, save, resume, and confirm that the resumed next step matches an uninterrupted run within deterministic tolerance.

### 9.4 Export test

Status: intentionally paired with Step 10. The extraction interface does not
exist yet; its synthetic format/ordering test must be added in the same change
as `scripts/extract_embeddings.py`, before any real artifact is generated.

Build a small synthetic dataset and confirm that the export script produces:

- `N x d` finite embeddings;
- `d <= 1024`;
- Unicode ID arrays, not object arrays;
- raw labels in `(alpha, zeta)` order;
- a scalar integer `num_frames`;
- identical ordering between embeddings, labels, and IDs.

## 10. Embedding extraction

Status: implemented with deterministic stride-one enumeration, frozen
context-only encoding, canonical global pooling, aligned raw metadata,
architecture checks, strict artifact validation, and atomic NPZ output. The
synthetic end-to-end export test described in Step 9.4 is also implemented.

Create `scripts/extract_embeddings.py` with arguments:

```text
--checkpoint
--config
--data
--output
--batch-size
--num-workers
--device
```

Extraction procedure:

1. Load the frozen encoder only.
2. Put it in `eval()` mode and disable gradients.
3. Iterate through every sample of train, validation, and test in deterministic dataset order.
4. Encode the chosen window consistently.
5. Apply the canonical fixed pooling rule over `(T,H,W)`.
6. Store embeddings, raw labels, and IDs together immediately to prevent ordering errors.
7. Validate counts and uniqueness before saving.
8. Save compressed `.npz` only after all checks pass.

The canonical initial embedding is:

```python
features = encoder(batch["context"])
embeddings = features.mean(dim=(2, 3, 4))
```

Confirm the encoder's actual output shape before fixing this choice. Use one pooling rule for every method. If target windows are selected instead, document that choice and apply it universally.

Do not z-score embeddings or labels in the export script; the official scorer fits its own training-split standardizers.

## 11. Diagnostics implementation

Create `physics_jepa/diagnostics.py` with pure functions operating on `N x D` arrays/tensors:

- `coordinate_std`
- `covariance_offdiag_ratio`
- `singular_values`
- `effective_rank_rankme`
- `participation_ratio`
- `stable_condition_number`
- `heldout_epps_pulley`

Create temporal equivalents that operate on unpooled latent maps during a deterministic diagnostic pass.

Store results as JSON or CSV with:

```text
method, seed, split, checkpoint, step, metric, value
```

For large `N`, compute covariance or singular values in a memory-safe form. Since final `D <= 1024`, an accumulated `D x D` covariance matrix is usually sufficient:

```python
count += batch_n
sum_x += x.sum(0)
sum_xx += x.T @ x
```

Use float64 accumulation for offline diagnostics where practical.

## 12. Official scoring workflow

Never modify `score.py` for official results.

Validation:

```bash
python score.py artifacts/METHOD-SEED.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

Final test only after freezing the method:

```bash
python score.py --test artifacts/FINAL.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

Archive stdout, the artifact SHA-256 hash, Git commit, checkpoint hash, config, and scorer receipt. Do not use test results to decide whether to launch another model.

## 13. Experiment matrix

### 13.1 Smoke tests

Use a tiny training subset and very few steps only to verify correctness:

```text
none
vicreg
legacy_sigreg
sigreg
hierarchical_sigreg
```

### 13.2 Full baseline runs

With identical architecture and budget:

```text
B0 none
B1 vicreg
B2 legacy_sigreg
B3 corrected sigreg
```

Run one seed first. After the pipeline is stable, run three seeds for the important comparisons.

### 13.3 Proposed-method ablations

```text
A0 global
A1 local
A2 global + local
A3 global + dynamic
A4 global + local + dynamic
```

Screen with one seed. Confirm only the best proposed method and one critical ablation with three seeds.

### 13.4 Small hyperparameter search

Suggested screening values:

```text
num_slices: 16, 64, 256
global_coeff: 0.01, 0.1, 1.0
local_coeff: 0.01, 0.1, 1.0
dynamic_coeff: 0.01, 0.1, 1.0
num_local_samples: 256, 1024, 4096
dynamic_type: variance, sigreg
```

Do not run the full Cartesian product. Change one design decision at a time around a stable reference, then confirm interactions only where justified.

## 14. Slurm and NYU Burst implementation

The existing `jobs/train.slurm` already uses the course account, one A100, scratch paths, and `#SBATCH --requeue`. Extend it to log:

- Git commit and diff status;
- resolved config;
- Python, PyTorch, CUDA, and GPU versions;
- Slurm job ID and hostname;
- start/end timestamps;
- checkpoint-resume source.

Production command pattern:

```bash
sbatch jobs/train.slurm \
  model.loss=hierarchical_sigreg \
  experiment.seed=0 \
  experiment.name=hsig-gld-seed0
```

Verify how the repository's configuration composer accepts overrides before relying on this exact syntax.

Add signal handling or frequent epoch checkpoints so requeued jobs resume rather than restart. The submission wrapper should detect the newest valid checkpoint and pass it explicitly.

Keep generated datasets, checkpoints, caches, logs, and embeddings under `/scratch/mjb9467`, not in Git.

## 15. Logging

At each reporting interval log:

```text
train/prediction_loss
train/anticollapse_loss
train/global_loss
train/local_loss
train/dynamic_loss
train/total_loss
train/learning_rate
train/embedding_norm
train/coordinate_std_mean
system/step_time
system/data_time
system/gpu_memory_gb
```

At each validation checkpoint log offline diagnostics and official validation probe results only when embedding extraction cost is acceptable. Otherwise evaluate at a predefined sparse schedule.

Use W&B if desired, but always write local JSONL/CSV logs so results remain available without the service.

## 16. Implementation order

Follow this order exactly to avoid spending GPU hours on an invalid pipeline.

### Milestone 1: protect evaluation

- [ ] Copy and hash the official scorer.
- [ ] Add an export-format unit test.
- [ ] Implement deterministic embedding extraction.
- [ ] Produce a tiny valid artifact.

### Milestone 2: characterize existing baselines

- [ ] Add synthetic tests for VICReg and legacy BCS.
- [ ] Confirm whether legacy directions repeat.
- [ ] Confirm actual sample/feature axes.
- [ ] Add explicit `none`, `vicreg`, and `legacy_sigreg` config choices.

### Milestone 3: corrected SIGReg

- [ ] Implement persistent `SIGRegLoss`.
- [ ] Add advancing random projections.
- [ ] Add float32 characteristic-function statistics.
- [ ] Add distributed-safe aggregation or explicitly restrict initial experiments to one GPU.
- [ ] Pass all synthetic loss tests.

### Milestone 4: hierarchical method

- [ ] Implement global pooling term.
- [ ] Implement bounded local sampling.
- [ ] Implement temporal-difference variance term.
- [ ] Add dynamic SIGReg as an ablation.
- [ ] Log each component independently.

### Milestone 5: robust training

- [x] Save full-state checkpoints.
- [x] Restore optimizer, scheduler, RNG, and global step.
- [x] Test interrupted-versus-uninterrupted equivalence.
- [ ] Confirm `#SBATCH --requeue` workflow.

### Milestone 6: baseline science

- [ ] Run smoke tests for all methods.
- [ ] Run one complete seed for B0–B3.
- [ ] Extract and officially score validation embeddings.
- [ ] Compute rank, spectrum, Gaussianity, and temporal diagnostics.
- [ ] Decide the proposed-method ablation based on diagnosed failures.

### Milestone 7: final experiments

- [ ] Screen the ablation matrix.
- [ ] Freeze hyperparameters using validation only.
- [ ] Run three confirmation seeds for key methods.
- [ ] Freeze the checkpoint-selection rule.
- [ ] Generate final artifacts and figures.
- [ ] Run test scoring only after all decisions are final.

## 17. Acceptance criteria

Implementation is ready for production experiments only when:

- all loss tests pass;
- the official scorer accepts a complete artifact;
- no labels enter the encoder loss;
- every method uses documented sample and feature axes;
- corrected SIGReg directions change across steps;
- checkpoint resume has been tested;
- loss components and resolved configs are logged;
- the same encoder, predictor, optimizer, data, and embedding rule are used across the core baselines;
- parameter count is below 100 million;
- test data has not influenced any decision.

## 18. First coding session

The first implementation session should do only the following:

1. Add `physics_jepa/losses/` and move/copy the current VICReg behavior behind a tested module without changing its numerical result.
2. Preserve legacy BCS under an explicit name.
3. Add the loss factory and explicit baseline config choices.
4. Add synthetic tests that expose the persistent-state and axis problems.
5. Run tests locally.

Only after those tests establish the baseline behavior should corrected SIGReg or the proposed hierarchical criterion be implemented.
