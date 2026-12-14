# Active-Matter JEPA with Site-VICReg

This repository studies label-free anti-collapse objectives for a
Joint-Embedding Predictive Architecture (JEPA) trained from scratch on The
Well `active_matter` dataset. The encoder never receives the physical
parameters alpha or zeta during representation learning. Frozen embeddings are
evaluated afterward with the protected course probe protocol.

The confirmed method is **Site-VICReg**: a multiscale JEPA objective that
combines prediction, global and local SIGReg, transition variance, and
site-level VICReg variance/covariance. Its exact tensor operations,
coefficients, gradient paths, and resolved training settings are documented in
[deliverables/METHOD_DEFINITION.md](deliverables/METHOD_DEFINITION.md).

## Result at a glance

Under the matched 5,000-update, 224-resolution, three-seed pre-freeze
comparison, Site-VICReg was the strongest frozen representation among the
three confirmation methods on validation:

| Method | Linear MSE, mean +/- sample SD | kNN MSE, mean +/- sample SD |
|---|---:|---:|
| Site-VICReg | `0.2328 +/- 0.0195` | `0.2507 +/- 0.0234` |
| VICReg | `0.3706 +/- 0.0072` | `0.3864 +/- 0.0192` |

Site-VICReg also produced healthier pooled geometry than hierarchical SIGReg,
but its raw latent prediction fidelity was worse. Predictor-only calibration
partly repaired that prediction gap without changing the encoder; it is
diagnostic evidence, not the submitted model.

A completed post-freeze sensitivity analysis equal-weighted 24 validation
trajectories and used 10,000 paired cluster-bootstrap draws. Site-VICReg's
mean-MSE advantage over VICReg remained clear for linear probes (`0.1378`, 95%
interval `[0.1008, 0.1777]`) and kNN (`0.1357`, `[0.0710, 0.2149]`). Against
hierarchical SIGReg, linear performance remained tied (`0.0026`,
`[-0.0244, 0.0308]`) while Site-VICReg retained a large kNN advantage
(`0.2504`, `[0.1568, 0.3538]`). Differences are baseline minus Site-VICReg, so
positive values favor Site-VICReg.

A post-freeze three-seed causal ablation also isolates the sampled-site term.
Prediction plus sampled-site VICReg alone matches the full objective's probes
(`0.2242 +/- 0.0296` linear and `0.2542 +/- 0.0283` kNN) but has substantially
worse geometry (RankMe `19.746` and condition `692`, versus `47.258` and `174`).
The site term is therefore sufficient for the probe gain at the available
resolution; the global/local/dynamic hierarchy earns its clearest support from
spectral breadth and conditioning. This post-freeze result cannot change the
selected model or protected-test receipt.

Seed 44 was frozen by the recorded validation rule. Its single protected-test
evaluation produced linear MSE `0.2422` and kNN MSE `0.2990`. No baseline was
opened on test, so baseline comparisons remain validation-only. See
[deliverables/METRICS.md](deliverables/METRICS.md),
[deliverables/FROZEN_SELECTION.md](deliverables/FROZEN_SELECTION.md), and
[deliverables/FINAL_TEST_RECEIPT.md](deliverables/FINAL_TEST_RECEIPT.md).

## Repository map

| Path | Purpose |
|---|---|
| `physics_jepa/` | Models, losses, training, checkpointing, and diagnostics |
| `configs/` | Dataset/model configuration and experiment plans |
| `jobs/` | Slurm entry points; see [jobs/README.md](jobs/README.md) |
| `scripts/` | Submission, evaluation, plotting, and archive tools; see [scripts/README.md](scripts/README.md) |
| `tests/` | Unit, integration, contract, and pipeline tests |
| `deliverables/` | Active report, method, metrics, video, and submission records |
| `docs/` | Operational references, planning history, and archive |
| `ENV.md` | Authoritative environment and hardware record |
| `score.py` | Protected official scorer; do not modify |

Start with [deliverables/METHOD_DEFINITION.md](deliverables/METHOD_DEFINITION.md)
for implementation details and [docs/README.md](docs/README.md) for document
status. Historical plans are retained for provenance and are not current
instructions.

## 1. Install and verify

Python 3.11 and the packages in `requirements.txt` are expected. From the
repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/local_preflight.py --device auto --steps 2
```

The preflight uses synthetic tensors. It verifies the software path, backward
pass, optimizer, checkpoint, and embedding export; it is not a scientific run.
The reported experiments used an NVIDIA A100 40 GB on NYU Burst.

## 2. Prepare the NYU environment

In an Open OnDemand terminal:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

./scripts/ood_update.sh
```

`env.sh` must define `THE_WELL_DATA_DIR`; the dataset is read from
`$THE_WELL_DATA_DIR/active_matter`. Source code lives in Git, while datasets,
checkpoints, logs, and embedding artifacts remain under
`/scratch/mjb9467/fall26`.

The active operational branch is `feature/hierarchical-anticollapse` in
`mollyjberman/deeplearning`. `ood_update.sh` fetches and fast-forwards that
branch.

## 3. Reproduce the confirmed training workflow

The confirmation launcher submits seeds 42, 43, and 44 with the frozen
5,000-update recipe and dependency-driven train/validation extraction:

```bash
bash scripts/submit_site_vicreg_confirmation.sh
./scripts/training_status.sh
```

The launcher is intentionally idempotence-guarded: it refuses to submit if its
manifest already exists. Use it only in a clean runtime. For completed runs,
inspect the existing manifest and checkpoints instead of resubmitting.

Expected runtime records include:

```text
/scratch/mjb9467/fall26/site-vicreg-confirmation-jobs.tsv
/scratch/mjb9467/fall26/checkpoints/confirm-site-vicreg-1p0-s{42,43,44}-JOB_ID/
/scratch/mjb9467/fall26/validation-artifacts/confirmation-site-vicreg-1p0-s{42,43,44}.npz
```

The full resolved recipe is in
[deliverables/METHOD_DEFINITION.md](deliverables/METHOD_DEFINITION.md#5-resolved-confirmation-contract).

## 4. Extract and score validation embeddings safely

During development, export **train and validation only**:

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

python scripts/score_validation_only.py \
  /scratch/mjb9467/fall26/validation-artifacts/example.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

For Slurm extraction, use:

```bash
sbatch jobs/extract_embeddings.slurm \
  METHOD TRAIN_JOB_ID TRAIN_JOB_NAME PREFIX SEED [EMBEDDING_VIEW]
```

That job also enforces `--splits train val`. The CPU fallback is
`jobs/extract_validation_embeddings_cpu.slurm`.

## 5. Run the post-hoc trajectory sensitivity check

This completed analysis uses the nine existing confirmation artifacts: three
seeds each for Site-VICReg, VICReg, and hierarchical SIGReg. It does not
retrain, open test, or change the frozen selection.

```bash
JOB_ID=$(sbatch --parsable \
  --job-name=posthoc-trajectory-sensitivity \
  jobs/trajectory_grouped_sensitivity.slurm)
JOB_ID=${JOB_ID%%;*}

sacct -X -j "$JOB_ID" \
  --format=JobID,JobName%40,State,ExitCode,Elapsed,Restarts,NodeList
```

Outputs are written to
`/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity.{json,md}`.
The estimand and limitations are defined in
[deliverables/TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md](deliverables/TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md).
Job `77081` completed successfully and both saved outputs passed their recorded
SHA-256 checks.

## 6. Run the post-hoc asymmetric-noise pilot

The data loader supports separate context and target augmentation settings.
When either new setting is `null`, it inherits the historical `noise_std`, so
existing recipes remain unchanged. The guarded launcher below compares fully
clean training with raw context noise `0.1` and a clean target for Site-VICReg,
VICReg, and hierarchical SIGReg:

```bash
bash scripts/submit_posthoc_noise_policy_matrix.sh
```

It schedules six matched seed-42, 160-update runs, clean train/validation
embedding extraction, validation-only scoring, and label-free diagnostics.
Every row is marked `posthoc_not_selection`; these results cannot replace the
frozen model or justify another protected-test evaluation. Do not pull a new
commit while the dependency chain runs because its jobs enforce the recorded
commit.

## 7. Protected-test boundary

The final artifact has already received its one permitted protected-test
evaluation. Do **not** rerun `scripts/finalize_audit_submission.sh`, invoke the
scorer with test enabled, or evaluate another model on test. The full-split
export and finalization scripts remain in the repository only for auditability.
Use the saved receipt and hashes in `deliverables/FINAL_TEST_RECEIPT.md`.

## Scientific safeguards

- Train representation weights on the official training split only.
- Never use alpha or zeta in representation training.
- Keep the official dataset and split definitions unchanged.
- Use validation only for tuning and checkpoint selection.
- Export at most 1,024 embedding dimensions; the confirmed artifact has 128.
- Compare objective changes under the same encoder, predictor, pooling, seed,
  update budget, and scorer.
- Report downstream probes and label-free geometry separately.
- Describe the frozen Site-VICReg objective as strongest in the pre-freeze
  confirmation, and disclose that the post-freeze site-only ablation matches
  its probes while producing worse spectral geometry.
- Retain residual file-level trajectory dependence, three seeds, and repeated
  validation use as limitations; equal-trajectory weighting reduces but does
  not eliminate dependence concerns.

The baseline record is in
[docs/reference/BASELINE_MANIFEST.md](docs/reference/BASELINE_MANIFEST.md), and
the complete environment is in [ENV.md](ENV.md).
