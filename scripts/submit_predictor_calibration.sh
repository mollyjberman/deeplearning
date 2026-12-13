#!/bin/bash
set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
cd "$PROJECT_DIR"

calibration_id=$(sbatch --parsable \
  --job-name=calibrate-site-s44-predictor \
  jobs/calibrate_frozen_predictor.slurm)
calibration_id=${calibration_id%%;*}

checkpoint="$RUNTIME_DIR/predictor-calibration/site-vicreg-s44-predictor500.pt"
source_checkpoint="$RUNTIME_DIR/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt"
baseline_audit_id=$(sbatch --parsable \
  --job-name=audit-original-site-s44 \
  jobs/audit_clean_prediction.slurm original-site-vicreg-s44 "$source_checkpoint")
baseline_audit_id=${baseline_audit_id%%;*}
audit_id=$(sbatch --parsable \
  --dependency="afterok:${calibration_id}" \
  --job-name=audit-calibrated-site-s44 \
  jobs/audit_clean_prediction.slurm calibrated-site-vicreg-s44 "$checkpoint")
audit_id=${audit_id%%;*}

manifest="$RUNTIME_DIR/predictor-calibration-jobs.tsv"
printf 'calibration_job_id\tbaseline_audit_job_id\tcalibrated_audit_job_id\tsource_seed\tsteps\tcheckpoint\n' > "$manifest"
printf '%s\t%s\t%s\t44\t500\t%s\n' "$calibration_id" "$baseline_audit_id" "$audit_id" "$checkpoint" >> "$manifest"
cat "$manifest"
