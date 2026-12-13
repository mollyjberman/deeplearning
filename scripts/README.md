# Script entry points

## Before running scripts

From the NYU checkout, activate the recorded environment and dataset path:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
```

For a local software check that does not require The Well data:

```bash
python -m pytest -q
python scripts/local_preflight.py --device auto --steps 2
```

The confirmed three-seed Site-VICReg launcher is:

```bash
bash scripts/submit_site_vicreg_confirmation.sh
```

It is for a clean runtime only and refuses to overwrite its existing manifest.
Ordinary extraction must use only `train` and `val`; score those artifacts with
`scripts/score_validation_only.py`. The protected test has already been run
once, so `finalize_audit_submission.sh` is retained only as an audit record and
must not be rerun.

## Routine workflow

| Script | Purpose |
|---|---|
| `ood_update.sh` | Fast-forward the Burst checkout to the project branch |
| `training_status.sh` | Show active Slurm jobs and the latest training log |
| `local_preflight.py` | Dataset-free end-to-end software check |
| `compute_diagnostics.py` | Label-free diagnostics for one embedding artifact |
| `archive_compute_accounting.sh` | Archive Slurm usage, restarts, manifests, and GPU-memory evidence |
| `archive_reproducibility.sh` | Archive source, environment, scorer, checkpoint, artifact, and test-procedure evidence |
| `extract_embeddings.py` | Deterministic frozen-encoder artifact export |
| `plot_validation_summary.py` | Rebuild tracked validation figures |
| `finalize_audit_submission.sh` | Guarded final artifact and one-time test receipt |
| `submit_confirmation_evaluations.sh` | Seed-safe confirmation extraction, validation scoring, and diagnostics |
| `submit_site_vicreg_confirmation.sh` | Train and extract the selected Site-VICReg 1.0 method for 5,000 updates on seeds 42–44 |
| `submit_site_vicreg_prediction_balance.sh` | Targeted Site-VICReg pilots with prediction coefficients 10 and 20 |
| `submit_site_vicreg_covariance_balance.sh` | Targeted Site-VICReg pilots with covariance weights 1.0 and 0.5 |
| `submit_site_vicreg_separation_pilots.sh` | Exploratory encoder-only and ramped Site-VICReg pilots |
| `audit_clean_prediction.py` | Stream clean raw, normalized, persistence, cosine, and pooled predictor diagnostics |
| `submit_clean_prediction_audit.sh` | Compare confirmed seed-42 Site-VICReg, hierarchical, and VICReg prediction |
| `trajectory_grouped_sensitivity.py` | Post-hoc validation sensitivity check that freezes the existing probes, equal-weights trajectories, and reports paired cluster-bootstrap intervals |
| `run_trajectory_grouped_sensitivity.sh` | Run the fixed nine-artifact, three-seed trajectory sensitivity matrix without opening the test split |
| `calibrate_frozen_predictor.py` | Train only a frozen encoder's predictor and verify encoder integrity |
| `submit_predictor_calibration.sh` | Run matched seed-44 predictor calibration and before/after clean audits |
| `submit_frozen_artifact.sh` | Submit the single guarded full-split export after validation closes |
| `submit_posthoc_noise_policy_matrix.sh` | Run matched clean versus noisy-context/clean-target pilots for three objectives, with validation scoring and geometry diagnostics |
| `submit_posthoc_site_only_confirmation.sh` | Run the post-freeze three-seed, 5,000-update prediction plus sampled-site VICReg causal comparator |

## Common validation commands

Score an existing train/validation-only artifact:

```bash
python scripts/score_validation_only.py ARTIFACT.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

Run the fixed post-hoc trajectory analysis after all nine confirmation
artifacts exist:

```bash
JOB_ID=$(sbatch --parsable \
  --job-name=posthoc-trajectory-sensitivity \
  jobs/trajectory_grouped_sensitivity.slurm)
JOB_ID=${JOB_ID%%;*}

sacct -X -j "$JOB_ID" \
  --format=JobID,JobName%40,State,ExitCode,Elapsed,Restarts,NodeList
```

The reports are written beneath
`/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity.*`.

Run the post-freeze asymmetric-noise pilot with:

```bash
bash scripts/submit_posthoc_noise_policy_matrix.sh
```

The launcher records the exact commit, refuses existing outputs, and schedules
six seed-42/160-update jobs plus train/validation-only extraction, scoring, and
label-free diagnostics. Do not pull a different commit until its dependent
jobs finish; commit guards deliberately reject mixed-code results. This is
post-hoc analysis and cannot replace the frozen audit submission.

Run the full-budget sampled-site-only causal comparator with:

```bash
bash scripts/submit_posthoc_site_only_confirmation.sh
```

This keeps the confirmed prediction coefficient, site count, inner variance
and covariance weights, architecture, schedule, resolution, and seeds while
setting the global, local, and dynamic coefficients to zero. It extracts and
scores train/validation only and is permanently marked `posthoc_not_selection`.

## Experiment submission

Scripts named `submit_*_matrix.sh` create controlled training manifests.
Corresponding `submit_*_evaluations.sh` scripts create dependency-driven
extraction and validation jobs. `submit_confirmation_matrix.sh` is dry-run by
default and requires `--submit` before allocating GPUs.

## Reliability and verification

- `submit_requeue_smoke.sh` and `trigger_requeue_smoke.sh` exercise checkpoint
  recovery.
- `verify_smoke_runs.py` validates smoke checkpoints.
- `verify_official_scorer.sh` checks that `score.py` remains protected.

Site-specific data, checkpoints, logs, and manifests live beneath
`/scratch/mjb9467/fall26`; scripts must not write large generated outputs into
the Git checkout.

The clean-prediction and calibration scripts never access the test split.
Calibration uses only clean training windows for updates; its dependent audit
uses validation observationally and cannot change the frozen encoder.
