#!/bin/bash
set -euo pipefail

RUNTIME_DIR=/scratch/mjb9467/fall26
PROJECT_DIR=/scratch/mjb9467/project
cd "$PROJECT_DIR"

specs=(
  "site-vicreg-s42 $RUNTIME_DIR/checkpoints/confirm-site-vicreg-1p0-s42-75365/checkpoint-000005000.pt"
  "hierarchical-s42 $RUNTIME_DIR/checkpoints/confirm-hierarchical-s42-74800/checkpoint-000005000.pt"
  "vicreg-s42 $RUNTIME_DIR/checkpoints/confirm-vicreg-s42-74803/checkpoint-000005000.pt"
)

mkdir -p "$RUNTIME_DIR/prediction-audits" "$RUNTIME_DIR/logs"
manifest="$RUNTIME_DIR/clean-prediction-audit-jobs.tsv"
printf 'label\tjob_id\tcheckpoint\n' > "$manifest"

for spec in "${specs[@]}"; do
  read -r label checkpoint <<< "$spec"
  [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
  job_id=$(sbatch --parsable --job-name="audit-${label}" \
    jobs/audit_clean_prediction.slurm "$label" "$checkpoint")
  job_id=${job_id%%;*}
  printf '%s\t%s\t%s\n' "$label" "$job_id" "$checkpoint" >> "$manifest"
  echo "Submitted $label as job $job_id"
done

cat "$manifest"
