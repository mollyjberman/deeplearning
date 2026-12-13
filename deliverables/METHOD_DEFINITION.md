# Site-VICReg implementation and reproduction guide

This document is the implementation-level source of truth for the confirmed
Site-VICReg model. It describes the frozen method, exact tensor operations,
training contract, safe validation workflows, and the relationship between the
implementation and its VICReg, SIGReg, and JEPA foundations.

The selected representation is Site-VICReg coefficient `1.0`, seed `44`, at
exactly `5,000` optimizer updates. Seeds `42`, `43`, and `44` form the matched
confirmation. The selected artifact and one-time protected-test receipt are
recorded separately in [FROZEN_SELECTION.md](FROZEN_SELECTION.md) and
[FINAL_TEST_RECEIPT.md](FINAL_TEST_RECEIPT.md). Nothing in this guide reopens
selection or authorizes another protected-test evaluation.

## 1. Architecture and data flow

For a four-frame context window `x_c` and four-frame target window `x_t`, one
shared trainable convolutional encoder `f` and convolutional predictor `p`
produce

\[
h_c=f(x_c),\qquad h_t=f(x_t),\qquad \hat h_t=p(h_c).
\]

The encoder and predictor natively return four-dimensional tensors. At the
confirmed 224-pixel resolution, `ctx_embed`, `tgt_embed`, and `pred` have shape
`(B, 128, 14, 14)`: the encoder collapses and removes the latent-time axis, and
the predictor is two-dimensional. Immediately before calling the loss,
`JepaTrainer.pred_fn` inserts a singleton time dimension, so the loss receives
canonical tensors `(B, C, T, H, W) = (B, 128, 1, 14, 14)`. Equations below use
that loss-level notation. The confirmed model has `2,056,304` encoder
parameters and `801,664` predictor parameters, or `2,857,968` trainable
parameters in total.

Important contracts:

- `h_c` and `h_t` use the same encoder weights.
- There is no EMA or momentum target encoder.
- There is no stop-gradient on the target branch.
- Alpha and zeta are absent from representation-training batches.
- The model is trained from scratch on the official `active_matter` training
  split; no pretrained weights or external data are used.

The executable data flow is in `physics_jepa/train_jepa.py`.

## 2. Exact confirmed objective

The configured loss name is `hierarchical_site_vicreg`. The objective is

\[
L = 2L_{\mathrm{pred}} + L_{\mathrm{global}} + L_{\mathrm{local}}
  + L_{\mathrm{dynamic}} + L_{\mathrm{site}}.
\]

The outer weights are therefore

\[
(\lambda_{\mathrm{pred}},\lambda_g,\lambda_l,\lambda_d,\lambda_s)
=(2,1,1,1,1).
\]

### 2.1 Full-tensor JEPA prediction

\[
L_{\mathrm{pred}}=\operatorname{MSE}(\hat h_t,h_t).
\]

The mean is taken over the complete latent tensor. This term preserves the JEPA
prediction task and supplies prediction-to-target alignment.

### 2.2 Global corrected SIGReg

Prediction and target tensors are independently mean-pooled over `(T,H,W)`:

\[
g_p=\operatorname{mean}_{T,H,W}(\hat h_t),\qquad
g_t=\operatorname{mean}_{T,H,W}(h_t),
\]

yielding two `(B,C)` matrices. Corrected SIGReg evaluates each branch with the
same 64 random unit directions and averages the two sliced isotropic-Gaussian
discrepancies. Its characteristic-function grid has 17 points over `[-4,4]`
and is evaluated in chunks of 16 directions.

### 2.3 Local corrected SIGReg

Each `(B,C,T,H,W)` branch is permuted and flattened to a site matrix
`(B*T*H*W,C)`. The same 256 row indices are selected from prediction and
target, without replacement. Corrected SIGReg is applied branch-wise with
shared projection directions and then averaged.

### 2.4 Context-to-target transition variance

The final encoder has no latent-time axis, so the confirmed dynamic term uses
window transitions rather than within-latent temporal differences:

\[
d_p=\hat h_t-h_c,\qquad d_t=h_t-h_c.
\]

Both tensors are flattened to site matrices and sampled at the same 256 row
indices. For each branch and channel,

\[
\sigma=\sqrt{\operatorname{Var}(d)+10^{-4}},\qquad
R(d)=\operatorname{mean}\max(0,1-\sigma),
\]

where variance is population variance (`unbiased=False`). The term is

\[
L_{\mathrm{dynamic}}=\tfrac12\{R(d_p)+R(d_t)\}.
\]

Because context and target receive independent training augmentation noise,
this term preserves transition variation under augmentation; it does not by
itself isolate physical motion.

### 2.5 Site-VICReg

Prediction and target are flattened to `(B*T*H*W,C)` and sampled using the same
256 indices. The confirmed scope is `prediction_target`. On the two sampled
matrices `z_p` and `z_t`, Site-VICReg uses VICReg variance and covariance but
sets the extra invariance coefficient to zero because `L_pred` already aligns
the branches:

\[
L_{\mathrm{site}}=40L_{\mathrm{std}}+2L_{\mathrm{cov}}.
\]

Statistics are computed in FP32. Variance uses a unit standard-deviation floor
with epsilon `1e-4`. Covariance is computed after centering, uses denominator
`N-1`, penalizes squared off-diagonal entries, and treats all 128 channels as
one group. There is no ramp in the confirmed run.

## 3. Deterministic sampling and checkpoint state

Local, dynamic, and Site-VICReg sampling uses
`min(number_of_rows, 256)` indices from a CPU `torch.Generator` and
`torch.randperm`, so indices are unique when subsampling occurs. The
regularizer RNG base is `train.sigreg_seed=0` in all three confirmation runs;
it is deliberately distinct from the varying model/data seeds 42, 43, and 44.
Sampling seeds combine that fixed base, a checkpointed `sampling_step`, and
term offsets:

| Term | Seed offset | Matched branches |
|---|---:|---|
| Local SIGReg | 40,000 | Prediction and target |
| Dynamic variance | 50,000 | Prediction-context and target-context |
| Site-VICReg | 60,000 | Prediction and target |

The sampling counter and SIGReg projection counters advance during training
only. Validation is observational and cannot change the samples or projections
used by later optimizer updates. These counters are module buffers saved in
full-state checkpoints, alongside model, optimizer, scheduler, configuration,
progress, and RNG state.

The 256 sites are correlated, not 256 independent trajectories. Sites from one
window share physical parameters and neighboring receptive fields overlap. The
post-hoc grouped analysis addresses overlapping validation windows at the
trajectory level; it does not make training sites independent.

## 4. Gradient paths

- `L_pred` updates the predictor and both shared-encoder branches.
- Global and local SIGReg update prediction, predictor/context, and target
  paths without detaching either branch.
- The prediction transition updates both `p(h_c)` and `h_c`; the target
  transition updates `h_t` and `h_c`.
- Confirmed Site-VICReg updates `prediction` and `target` under
  `site_vicreg_scope=prediction_target`.
- The later `context_target` encoder-only experiment is a separate pilot and
  is not the confirmed method.

## 5. Resolved confirmation contract

The tracked base configuration is
`configs/train_activematter_fall26.yaml`; the launcher supplies the confirmed
overrides below.

| Setting | Confirmed value |
|---|---|
| Dataset and splits | `active_matter`, official fixed splits |
| Input / encoder | 11 channels; dims `[16,32,64,128,128]` |
| Residual blocks | `[3,3,3,9,3]` |
| Context/target frames | 4 / 4 |
| Resolution | 224 x 224 |
| Loss name | `hierarchical_site_vicreg` |
| Seeds | 42, 43, 44 |
| Optimizer updates | exactly 5,000 |
| Batch / target global batch | 8 / 8 |
| Representation labels | disabled (`include_labels=false`) |
| Training noise standard deviation | 1.0 |
| Optimizer | AdamW, lr `1e-3`, weight decay `0.05`, betas `(0.9,0.95)` |
| Schedule | cosine, minimum lr `1e-6` |
| Prediction/global/local/dynamic/site weights | 2 / 1 / 1 / 1 / 1 |
| Site variance/covariance weights | 40 / 2 |
| Dynamic type and floor | variance / 1.0 |
| SIGReg slices / chunk | 64 / 16 |
| Local/dynamic/site sample counts | 256 / 256 / 256 |
| Site scope / ramp | `prediction_target` / 0 |
| Regularizer RNG base | `sigreg_seed=0` for all three training seeds |
| Warmup | 100 updates; zero warmup epochs |
| Epoch / validation cap | 4 epochs; 20 validation batches per check |
| Checkpoint interval | every 500 updates |
| Frozen embedding | mean over all latent site axes, 128 dimensions |

The authoritative command construction is in
`scripts/submit_site_vicreg_confirmation.sh`. The launcher records seed, job
IDs, commit, budget, and resolution in a TSV manifest.

## 6. Install and verify

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/local_preflight.py --device auto --steps 2
```

The preflight uses synthetic tensors and checks software integration only. It
is not scientific evidence.

On NYU Burst, activate the recorded environment first:

```bash
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd /scratch/mjb9467/project
```

## 7. Train and evaluate safely

### 7.1 Three-seed confirmation

The confirmation launcher is idempotence-guarded and refuses to overwrite an
existing manifest:

```bash
bash scripts/submit_site_vicreg_confirmation.sh
```

Use it only for a clean confirmation runtime. Existing completed runs should be
audited from their manifests rather than resubmitted.

### 7.2 Validation-only extraction

Ordinary model development must export only train and validation splits:

```bash
python scripts/extract_embeddings.py \
  --checkpoint /path/to/checkpoint-000005000.pt \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output /scratch/mjb9467/fall26/validation-artifacts/example.npz \
  --batch-size 16 \
  --num-workers 8 \
  --device cuda \
  --splits train val
```

Then use the validation-only scorer wrapper:

```bash
python scripts/score_validation_only.py \
  /scratch/mjb9467/fall26/validation-artifacts/example.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

`jobs/extract_embeddings.slurm` explicitly passes `--splits train val`. The
Python extractor also defaults to train/validation only. It supports a guarded
full-split export only when all three splits are explicitly requested; ordinary
development commands should still spell out `--splits train val` for an
auditable receipt.

### 7.3 Post-hoc trajectory-grouped sensitivity

The fixed nine-artifact comparison is submitted on CPU:

```bash
JOB_ID=$(sbatch --parsable \
  --job-name=posthoc-trajectory-sensitivity \
  jobs/trajectory_grouped_sensitivity.slurm)
JOB_ID=${JOB_ID%%;*}

sacct -X -j "$JOB_ID" \
  --format=JobID,JobName%40,State,ExitCode,Elapsed,Restarts,NodeList
```

Outputs are written to:

```text
/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity.json
/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity.md
/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity-sha256.txt
```

Job `77081` completed successfully over 24 trajectory clusters with 10,000
paired bootstrap draws, and both saved reports passed their SHA-256 checks.
Site-VICReg retained mean advantages over VICReg for linear probes (`0.1378`,
95% interval `[0.1008, 0.1777]`) and kNN (`0.1357`,
`[0.0710, 0.2149]`). Its linear difference from hierarchical SIGReg was
unresolved (`0.0026`, `[-0.0244, 0.0308]`), while its kNN advantage was large
(`0.2504`, `[0.1568, 0.3538]`). Differences are baseline minus Site-VICReg.

This check is post-hoc, validation-only, and cannot change the frozen
submission. Its estimand and interpretation limits are specified in
[TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md](TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md).

### 7.4 Protected test boundary

The seed-44 artifact has already undergone its single protected-test
evaluation. Do **not** rerun `scripts/finalize_audit_submission.sh` or score any
additional artifact on test. The guarded full-split exporter and finalizer are
retained for auditability, not as ordinary usage commands.

## 8. Runtime outputs

Large runtime files remain outside Git under `/scratch/mjb9467/fall26`:

| Directory or file | Contents |
|---|---|
| `checkpoints/` | Atomic full-state training checkpoints and metrics |
| `validation-artifacts/` | Train/validation-only Site-VICReg artifacts |
| `artifacts/` | Historical experiment artifacts |
| `diagnostics/` | Label-free geometry summaries |
| `posthoc/` | Grouped sensitivity reports and hashes |
| `logs/` | Slurm stdout/stderr |
| `submission/audit.npz` | Frozen final scorer artifact |

The repository contains code and documentation, not the large artifacts or The
Well dataset.

## 9. Code map and attribution

| Path | Responsibility |
|---|---|
| `physics_jepa/train_jepa.py` | Shared encoder, predictor, and loss data flow |
| `physics_jepa/losses/hierarchical.py` | Five confirmed loss terms, sampling, and counters |
| `physics_jepa/losses/sigreg.py` | Corrected sliced Gaussian regularizer |
| `physics_jepa/losses/vicreg.py` | Variance and covariance formulas |
| `physics_jepa/losses/factory.py` | Named loss construction and configuration wiring |
| `scripts/submit_site_vicreg_confirmation.sh` | Exact confirmation recipe |
| `scripts/extract_embeddings.py` | Deterministic pooled embedding export |
| `scripts/score_validation_only.py` | Train/validation-only official-protocol probe workflow |
| `scripts/trajectory_grouped_sensitivity.py` | Equal-trajectory post-hoc sensitivity analysis |

VICReg's variance and covariance criterion is credited to Bardes, Ponce, and
LeCun, *VICReg: Variance-Invariance-Covariance Regularization for
Self-Supervised Learning*, ICLR 2022. SIGReg and the physical JEPA starter are
course-provided baseline components. The supplied VICReg baseline already
treats latent sites as observations. This project's contribution is the
bounded 256-site, invariance-free variance/covariance term composed with
global/local SIGReg and transition variance, together with its implementation
controls and matched evaluation—not the invention of JEPA, VICReg, SIGReg,
site flattening, or the official downstream scorer.
