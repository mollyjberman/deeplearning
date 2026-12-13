#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
mkdir -p /scratch/mjb9467/fall26/logs
cd "$PROJECT_DIR"

if [[ -n "${TRAIN_RUN_DIR:-}" && -d "$TRAIN_RUN_DIR" ]]; then
  LATEST_CHECKPOINT=$(python -c 'import os; from physics_jepa.checkpointing import latest_valid_checkpoint; path = latest_valid_checkpoint(os.environ["TRAIN_RUN_DIR"]); print(path or "")')
  if [[ -n "$LATEST_CHECKPOINT" ]]; then
    echo "Submission will resume from $LATEST_CHECKPOINT"
    export TRAIN_RESUME_FROM="$LATEST_CHECKPOINT"
  fi
fi

sbatch jobs/train.slurm "$@"
