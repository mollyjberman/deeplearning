#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
mkdir -p /scratch/mjb9467/fall26/logs
cd "$PROJECT_DIR"
sbatch jobs/train.slurm "$@"
