#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
SOURCE="$RUNTIME_DIR/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt"
OUTPUT="$RUNTIME_DIR/predictor-calibration/site-vicreg-s44-predictor500.pt"
RECEIPT="$RUNTIME_DIR/predictor-calibration/site-vicreg-s44-predictor500-receipt.json"

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUNTIME_DIR/predictor-calibration" "$RUNTIME_DIR/logs"

python scripts/calibrate_frozen_predictor.py \
  --checkpoint "$SOURCE" \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$OUTPUT" \
  --receipt "$RECEIPT" \
  --steps 500 \
  --batch-size 8 \
  --num-workers 4 \
  --lr 1e-3 \
  --weight-decay 0.05 \
  --seed 44 \
  --device cuda
