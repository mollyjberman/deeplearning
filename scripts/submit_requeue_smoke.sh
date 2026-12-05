#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
cd "$PROJECT_DIR"

job_id=$(sbatch --parsable --job-name=requeue-smoke jobs/train.slurm \
  model.loss=none \
  train.run_name=requeue-smoke \
  train.seed=42 \
  train.num_epochs=30 \
  train.batch_size=8 \
  train.target_global_batch_size=8 \
  train.report_every=10 \
  train.save_every=1 \
  train.save_every_steps=25 \
  dataset.resolution=64 \
  +dataset.subset_config_path=configs/subsets/active_matter_smoke.json)

job_id=${job_id%%;*}
printf '%s\n' "$job_id" > "$RUNTIME_DIR/requeue-smoke-job-id.txt"
echo "Submitted requeue smoke job $job_id"
echo "Once it is RUNNING, execute: scripts/trigger_requeue_smoke.sh $job_id"
