#!/bin/bash
set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
cd "$PROJECT_DIR"

calibration_id=$(sbatch --parsable \
  --job-name=calibrate-site-s44-predictor-retry \
  jobs/calibrate_frozen_predictor.slurm)
calibration_id=${calibration_id%%;*}

checkpoint="$RUNTIME_DIR/predictor-calibration/site-vicreg-s44-predictor500.pt"
audit_id=$(sbatch --parsable \
  --dependency="afterok:${calibration_id}" \
  --job-name=audit-calibrated-site-s44-retry \
  jobs/audit_clean_prediction.slurm calibrated-site-vicreg-s44 "$checkpoint")
audit_id=${audit_id%%;*}

manifest="$RUNTIME_DIR/predictor-calibration-retry-jobs.tsv"
printf 'calibration_job_id\tcalibrated_audit_job_id\tsource_seed\tsteps\tcheckpoint\n' > "$manifest"
printf '%s\t%s\t44\t500\t%s\n' "$calibration_id" "$audit_id" "$checkpoint" >> "$manifest"
cat "$manifest"
