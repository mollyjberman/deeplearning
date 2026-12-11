# Reproducibility record

## Source

- Repository remote: `git@github.com:mollyjberman/deeplearning.git`
- Branch: `feature/hierarchical-anticollapse`
- Training matrix commit: `5a345e1`
- Evaluation automation commit: `44f0c91`

## Compute

- Access: NYU HPC Cloud Bursting through Open OnDemand.
- Account: `ds_ga_1008_002-2026fa`.
- GPU partition: `c12m85-a100-1`.
- GPU: one NVIDIA A100 40 GB per training or extraction job.
- CPU scoring partition: `n2c48m24`.
- Runtime storage: `/scratch/mjb9467/fall26`.

## Data and label isolation

- Dataset: The Well `active_matter` with the supplied official splits.
- Representation training uses `train.include_labels=false`.
- Alpha and zeta are stored with exported frozen embeddings only for the
  unchanged downstream scorer.
- No test score is requested by the short-run evaluation workflow.

## Training jobs

| Method | Job ID | Seed | Updates | Resolution | Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---|
| Prediction-only | 73462 | 42 | 160 | 224 | TBD |
| VICReg | 73463 | 42 | 160 | 224 | TBD |
| Legacy SIGReg | 73464 | 42 | 160 | 224 | TBD |
| Corrected SIGReg | 73465 | 42 | 160 | 224 | TBD |
| Hierarchical SIGReg | 73466 | 42 | 160 | 224 | TBD |

## Artifact record

| Method | Artifact | SHA-256 | Scorer receipt |
|---|---|---|---|
| Prediction-only | `short-prediction-only-s42.npz` | TBD | TBD |
| VICReg | `short-vicreg-s42.npz` | TBD | TBD |
| Legacy SIGReg | `short-legacy-sigreg-s42.npz` | TBD | TBD |
| Corrected SIGReg | `short-corrected-sigreg-s42.npz` | TBD | TBD |
| Hierarchical SIGReg | `short-hierarchical-s42.npz` | TBD | TBD |

## Environment

TBD: archive Python, PyTorch, CUDA, installed requirements, GPU model, resolved
Hydra configuration, and relevant Slurm stdout/stderr with the submission.
