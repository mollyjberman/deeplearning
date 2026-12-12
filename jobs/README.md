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

All jobs use the course Slurm account and request requeue support. Training and
extraction logs are written under `/scratch/mjb9467/fall26/logs`. Test scoring
is intentionally absent from ordinary evaluation jobs and is reserved for the
guarded finalization workflow.
