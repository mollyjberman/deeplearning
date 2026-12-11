#!/bin/bash
set -euo pipefail

echo "--- Slurm jobs ---"
squeue -u mjb9467 -o "%.18i %.24j %.10T %.10M %.20R"

echo
echo "--- Latest training log ---"
latest=$(find /scratch/mjb9467/fall26/logs -type f \( \
  -name 'active-matter-jepa-*.out' -o \
  -name 'smoke-*.out' -o \
  -name 'short-*.out' \
  -o -name 'research-*.out' \
  \) -print 2>/dev/null | sort | tail -1)
if [[ -n "$latest" ]]; then
  echo "$latest"
  tail -80 "$latest"
else
  echo "No training log exists yet."
fi
