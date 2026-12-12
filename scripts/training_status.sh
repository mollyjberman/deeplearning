#!/bin/bash
set -euo pipefail

PROJECT_USER=${SLURM_USER:-${USER:-mjb9467}}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}

echo "--- Slurm jobs ---"
squeue -u "$PROJECT_USER" -o "%.18i %.24j %.10T %.10M %.20R"

echo
echo "--- Latest training log ---"
latest=$(find "$RUNTIME_DIR/logs" -type f \( \
  -name 'active-matter-jepa-*.out' -o \
  -name 'smoke-*.out' -o \
  -name 'short-*.out' -o \
  -name 'research-*.out' -o \
  -name 'ablation-*.out' -o \
  -name 'supplemental-*.out' -o \
  -name 'confirm-*.out' \
  \) -print 2>/dev/null | sort | tail -1)
if [[ -n "$latest" ]]; then
  echo "$latest"
  tail -80 "$latest"
else
  echo "No training log exists yet."
fi
