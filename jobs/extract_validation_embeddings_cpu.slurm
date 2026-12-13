#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "Usage: sbatch jobs/extract_validation_embeddings_cpu.slurm TRAIN_JOB_ID TRAIN_JOB_NAME SEED" >&2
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
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "$(dirname "$OUTPUT")"

CHECKPOINT=$(RUN_DIR="$RUN_DIR" python -c '
import os
from physics_jepa.checkpointing import latest_valid_checkpoint
path = latest_valid_checkpoint(os.environ["RUN_DIR"])
if path is None:
    raise SystemExit("no valid checkpoint found")
print(path)
')

echo "CPU fallback extraction"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT"

python scripts/extract_embeddings.py \
  --checkpoint "$CHECKPOINT" \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$OUTPUT" \
  --batch-size 2 \
  --num-workers 8 \
  --device cpu \
  --splits train val

sha256sum "$CHECKPOINT" "$OUTPUT"
