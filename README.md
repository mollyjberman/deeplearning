# Active-Matter JEPA Anti-Collapse Project

This repository studies label-free anti-collapse objectives for a
Joint-Embedding Predictive Architecture (JEPA) trained on The Well
`active_matter` dataset. The encoder never receives the physical parameters
alpha or zeta during representation learning. Frozen embeddings are evaluated
with the protected course `score.py` using linear and k-nearest-neighbor
regression.

## Current research question

Can global, local, and transition-aware regularization preserve physically
useful active-matter information better than prediction-only, VICReg, and
SIGReg baselines under a matched architecture and compute budget?

The current short-run evidence shows a tradeoff: hierarchical regularization
gives the best validation linear-probe MSE, while VICReg preserves healthier
pooled geometry and better kNN performance. These are warmup-only screening
runs; longer multi-seed confirmation remains the basis for final selection.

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
| `RESEARCH_ROADMAP.md` | Prioritized post-confirmation research ideas |
| `ENV.md` | Authoritative environment and execution record |
| `score.py` | Protected official validation/test scorer; do not modify |

Start with [docs/README.md](docs/README.md) for document status and
[deliverables/README.md](deliverables/README.md) for submission materials.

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
