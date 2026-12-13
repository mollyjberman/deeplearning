#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/posthoc"

bash scripts/run_trajectory_grouped_sensitivity.sh
