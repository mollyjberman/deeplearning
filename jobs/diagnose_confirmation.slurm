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

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
EVAL_MANIFEST=${CONFIRMATION_EVAL_MANIFEST:-$RUNTIME_DIR/confirmation-evaluation-jobs.tsv}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/diagnostics"

while IFS=$'\t' read -r method seed train_job_id train_job_name extract_job_id artifact checkpoint steps; do
  [[ "$method" == "method" ]] && continue
  python scripts/compute_diagnostics.py \
    "$artifact" \
    --output "$RUNTIME_DIR/diagnostics/confirmation-${method}-s${seed}-val.json" \
    --method "$method" \
    --seed "$seed" \
    --split val \
    --checkpoint "$checkpoint" \
    --step "$steps"
done < "$EVAL_MANIFEST"
