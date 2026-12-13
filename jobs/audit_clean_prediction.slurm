#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

if [[ "$#" -ne 2 ]]; then
  echo "Usage: sbatch jobs/audit_clean_prediction.slurm LABEL CHECKPOINT" >&2
  exit 2
fi

LABEL=$1
CHECKPOINT=$2
PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUNTIME_DIR/prediction-audits" "$RUNTIME_DIR/logs"

python scripts/audit_clean_prediction.py \
  --checkpoint "$CHECKPOINT" \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$RUNTIME_DIR/prediction-audits/${LABEL}.json" \
  --batch-size 8 \
  --num-workers 4 \
  --device cuda
