# Slurm jobs

| Job | Purpose | Resource |
|---|---|---|
| `train.slurm` | Train or resume a JEPA run with atomic checkpoints | 1 A100 |
| `extract_embeddings.slurm` | Export deterministic frozen embeddings | 1 A100 |
| `score_short.slurm` | Score required short-run artifacts on validation | CPU |
| `score_research.slurm` | Score exploratory research artifacts on validation | CPU |
| `score_geometry_ablation.slurm` | Score geometry ablations on validation | CPU |
| `diagnose_geometry_ablation.slurm` | Compute label-free ablation diagnostics | CPU |
| `score_confirmation.slurm` | Score six multi-seed confirmation artifacts on validation | CPU |
| `diagnose_confirmation.slurm` | Compute per-seed confirmation diagnostics | CPU |
| `extract_validation_embeddings_cpu.slurm` | CPU fallback for train/validation-only frozen embedding extraction | CPU |
| `audit_clean_prediction.slurm` | Read-only clean prediction and persistence audit | 1 A100 |
| `calibrate_frozen_predictor.slurm` | Predictor-only calibration with a bitwise-frozen seed-44 encoder | 1 A100 |
| `extract_frozen_artifact.slurm` | One guarded full-split export from the frozen seed-44 checkpoint | 1 A100 |
| `trajectory_grouped_sensitivity.slurm` | Post-hoc equal-trajectory validation analysis over the nine frozen confirmation artifacts | CPU |

All jobs use the course Slurm account and request requeue support. Training and
extraction logs are written under `/scratch/mjb9467/fall26/logs`. Test scoring
is intentionally absent from ordinary evaluation jobs and is reserved for the
guarded finalization workflow.
