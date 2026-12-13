# Script entry points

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
