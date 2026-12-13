#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 JOB_ID" >&2
  exit 2
fi

JOB_ID=$1
STATE=$(squeue -h -j "$JOB_ID" -o '%T')
if [[ "$STATE" != "RUNNING" ]]; then
  echo "Job $JOB_ID is not RUNNING (state: ${STATE:-not found})" >&2
  exit 1
fi

echo "Sending USR1 to batch step for job $JOB_ID"
scancel --signal=USR1 --batch "$JOB_ID"
echo "Monitor requeue/resume with: scripts/training_status.sh"
