# Active-Matter JEPA Anti-Collapse Project

This repository studies label-free anti-collapse objectives for a
Joint-Embedding Predictive Architecture (JEPA) trained on The Well
`active_matter` dataset. The encoder never receives the physical parameters
alpha or zeta during representation learning. Frozen embeddings are evaluated
with the protected course `score.py` using linear and k-nearest-neighbor
regression.

## Research question and current result

Can global, local, transition-aware, and site-level regularization preserve
physically useful active-matter information better than prediction-only,
VICReg, and SIGReg baselines under a matched architecture and compute budget?

The completed 5,000-update confirmation uses seeds 42--44. Site-VICReg is the
strongest frozen representation on validation: linear mean MSE is
`0.2328 +/- 0.0195` and kNN mean MSE is `0.2507 +/- 0.0234`, compared with
VICReg's `0.3706 +/- 0.0072` and `0.3864 +/- 0.0192`. It also has substantially
healthier pooled geometry than hierarchical SIGReg. Site-VICReg's raw latent
prediction MSE is higher on independently noise-augmented validation windows;
a clean, scale-normalized prediction audit distinguishes a genuine prediction
failure from noise and latent-scale effects. No protected-test score was used
for selection.

Site-VICReg seed 44 is the frozen final artifact under the recorded validation
rule. Its single protected-test evaluation produced linear mean MSE `0.2422`
and kNN mean MSE `0.2990`. Baseline comparisons remain validation-only because
no baseline was scored on test. See
[deliverables/METRICS.md](deliverables/METRICS.md) for the evidence and
[deliverables/FINAL_TEST_RECEIPT.md](deliverables/FINAL_TEST_RECEIPT.md) for
the exact receipt and hashes.

## Repository map

| Path | Purpose |
|---|---|
| `physics_jepa/` | Models, training, checkpointing, diagnostics, and losses |
| `configs/` | Dataset/model configuration and controlled experiment plans |
| `jobs/` | Slurm entry points for training, extraction, scoring, and diagnostics |
| `scripts/` | Submission, validation, plotting, and packaging utilities |
| `tests/` | Unit, integration, contract, and pipeline tests |
| `deliverables/` | Active report, video, metrics, and submission documents |
| `docs/` | Planning, mathematical, operational, and archived notes |
| `ENV.md` | Authoritative environment and execution record |
| `score.py` | Protected official validation/test scorer; do not modify |

Start with [docs/README.md](docs/README.md) for document status and
[deliverables/README.md](deliverables/README.md) for submission materials.
The current gated follow-up plan is
[deliverables/ARCHITECTURE_EXPERIMENTS.md](deliverables/ARCHITECTURE_EXPERIMENTS.md);
superseded research plans are retained under `docs/archive/` as provenance.

## Local verification

From the repository root:

```bash
python -m pytest -q
python scripts/local_preflight.py --device auto --steps 2
```

The preflight uses synthetic data and validates the software path only. It is
not scientific evidence and does not replace an A100 smoke run.

## NYU Burst workflow

Open an Open OnDemand terminal, then run:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

./scripts/ood_update.sh
./scripts/training_status.sh
```

See [docs/reference/NYU_PIPELINE.md](docs/reference/NYU_PIPELINE.md) for the
complete workflow. Training, extraction, and scoring belong in Slurm jobs;
large checkpoints, embeddings, datasets, and logs remain under
`/scratch/mjb9467/fall26` and are not committed.

The current read-only prediction comparison is submitted with:

```bash
bash scripts/submit_clean_prediction_audit.sh
```

The optional predictor-calibration diagnostic freezes the confirmed seed-44
encoder, trains only its predictor on clean training windows, verifies the
encoder bit-for-bit, and schedules matched before/after clean audits:

```bash
bash scripts/submit_predictor_calibration.sh
```

Predictor calibration is diagnostic only: it cannot improve or replace the
frozen encoder artifact used by the official probes.

## Scientific safeguards

- Never use alpha or zeta in representation training.
- Keep the official train/validation/test splits fixed.
- Select methods and checkpoints using validation only.
- Run held-out test scoring only after the method is frozen.
- Keep exported embeddings at or below 1024 dimensions.
- Preserve prediction-only, VICReg, and SIGReg baselines.
- Rerun all baselines if the core encoder or predictor changes.
- Report probe performance and label-free collapse diagnostics separately.

The frozen baseline record is in
[docs/reference/BASELINE_MANIFEST.md](docs/reference/BASELINE_MANIFEST.md).
