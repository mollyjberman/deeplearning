#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
MANIFEST=${GEOMETRY_ABLATION_MANIFEST:-$RUNTIME_DIR/geometry-ablation-jobs.tsv}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
cd "$PROJECT_DIR"

while IFS=$'\t' read -r method train_job_id train_job_name seed steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  python scripts/compute_diagnostics.py \
    "$RUNTIME_DIR/artifacts/ablation-${method}-s42.npz" \
    --output "$RUNTIME_DIR/diagnostics/ablation-${method}-val.json" \
    --method "$method" \
    --seed "$seed" \
    --split val \
    --checkpoint "$RUNTIME_DIR/checkpoints/${train_job_name}-${train_job_id}/checkpoint-000000160.pt" \
    --step "$steps"
done < "$MANIFEST"

