#!/bin/bash
#SBATCH --job-name=active-matter-jepa
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err
#SBATCH --requeue

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26

mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/checkpoints" \
  "$RUNTIME_DIR/dataset_cache" "$RUNTIME_DIR/pip-cache"

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

export PIP_CACHE_DIR="$RUNTIME_DIR/pip-cache"
export PYTHONUNBUFFERED=1

cd "$PROJECT_DIR"

echo "Job ID: ${SLURM_JOB_ID:-interactive}"
echo "Host: $(hostname)"
echo "Project: $PROJECT_DIR"
echo "Dataset: $THE_WELL_DATA_DIR/active_matter"
nvidia-smi

srun python -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  "$@"
