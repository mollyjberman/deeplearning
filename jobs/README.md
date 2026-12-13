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
| `score_posthoc_noise_policy.slurm` | Validation-only scoring for the matched asymmetric-noise pilot | CPU |
| `diagnose_posthoc_noise_policy.slurm` | Label-free geometry diagnostics for the asymmetric-noise pilot | CPU |
| `score_posthoc_site_only.slurm` | Validation-only scoring for the three-seed sampled-site-only comparator | CPU |
| `diagnose_posthoc_site_only.slurm` | Label-free diagnostics for the sampled-site-only comparator | CPU |

All jobs use the course Slurm account and request requeue support. Training and
extraction logs are written under `/scratch/mjb9467/fall26/logs`. Test scoring
is intentionally absent from ordinary evaluation jobs and is reserved for the
guarded finalization workflow.

## Usage

Activate the project environment before submitting jobs:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
```

Submit one training job with explicit Hydra overrides:

```bash
sbatch --job-name=RUN_NAME jobs/train.slurm \
  model.loss=LOSS_NAME train.run_name=RUN_NAME train.seed=42
```

For the exact confirmed method, prefer
`bash scripts/submit_site_vicreg_confirmation.sh` instead of reconstructing
the override list manually.

Submit dependency-driven GPU extraction for train and validation only:

```bash
sbatch --dependency=afterok:TRAIN_JOB_ID \
  jobs/extract_embeddings.slurm \
  METHOD TRAIN_JOB_ID TRAIN_JOB_NAME PREFIX SEED [EMBEDDING_VIEW]
```

Run the CPU post-hoc trajectory sensitivity analysis after its nine required
confirmation artifacts exist:

```bash
sbatch --job-name=posthoc-trajectory-sensitivity \
  jobs/trajectory_grouped_sensitivity.slurm
```

Submit the post-freeze, six-cell noise-policy matrix with:

```bash
bash scripts/submit_posthoc_noise_policy_matrix.sh
```

This crosses clean and raw context-noise `0.1`/clean-target training with
Site-VICReg, VICReg, and hierarchical SIGReg. It uses seed 42 for 160 updates,
extracts only clean train/validation embeddings, and labels every result as
post-hoc evidence that cannot alter `audit.npz`.

Submit the full-budget sampled-site-only causal comparator with:

```bash
bash scripts/submit_posthoc_site_only_confirmation.sh
```

The three training runs use seeds 42--44 and 5,000 updates. Dependent jobs
extract only train/validation embeddings, score the frozen probes, and compute
label-free geometry diagnostics. The experiment is post-freeze and cannot
change the selected audit artifact.

Monitor a submitted job and its logs with:

```bash
sacct -X -j JOB_ID \
  --format=JobID,JobName%40,State,ExitCode,Elapsed,Restarts,NodeList
tail -40 /scratch/mjb9467/fall26/logs/JOB_NAME-JOB_ID.err
```

`extract_embeddings.slurm` explicitly passes `--splits train val`. Only
`extract_frozen_artifact.slurm` can request all three splits, and that guarded
path is retained for provenance: the protected test has already been scored
once and must not be reopened.
