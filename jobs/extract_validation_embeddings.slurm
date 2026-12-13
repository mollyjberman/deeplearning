#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "Usage: sbatch jobs/extract_validation_embeddings.slurm TRAIN_JOB_ID TRAIN_JOB_NAME SEED" >&2
  exit 2
fi

TRAIN_JOB_ID=$1
TRAIN_JOB_NAME=$2
SEED=$3
PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
RUN_DIR="$RUNTIME_DIR/checkpoints/${TRAIN_JOB_NAME}-${TRAIN_JOB_ID}"
OUTPUT=${VALIDATION_OUTPUT:-$RUNTIME_DIR/validation-artifacts/confirmation-site-vicreg-1p0-s${SEED}.npz}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$(dirname "$OUTPUT")"

if [[ -n "${EXPECTED_GIT_COMMIT:-}" && "$(git rev-parse HEAD)" != "$EXPECTED_GIT_COMMIT" ]]; then
  echo "Git commit changed after submission; refusing mixed-code extraction." >&2
  exit 3
fi

CHECKPOINT=$(RUN_DIR="$RUN_DIR" python -c '
import os
from physics_jepa.checkpointing import latest_valid_checkpoint
path = latest_valid_checkpoint(os.environ["RUN_DIR"])
if path is None:
    raise SystemExit("no valid checkpoint found")
print(path)
')

python scripts/extract_embeddings.py \
  --checkpoint "$CHECKPOINT" \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$OUTPUT" \
  --batch-size 16 \
  --num-workers 8 \
  --device cuda \
  --splits train val

sha256sum "$CHECKPOINT" "$OUTPUT"
