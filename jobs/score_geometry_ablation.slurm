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
EVAL_MANIFEST=${GEOMETRY_ABLATION_EVAL_MANIFEST:-$RUNTIME_DIR/geometry-ablation-evaluation-jobs.tsv}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"

artifacts=()
while IFS=$'\t' read -r method seed train_job_id train_job_name extract_job_id artifact checkpoint steps; do
  [[ "$method" == "method" ]] && continue
  artifacts+=("$artifact")
done < "$EVAL_MANIFEST"

if [[ "${#artifacts[@]}" -ne 6 ]]; then
  echo "Expected six geometry ablation artifacts, found ${#artifacts[@]}" >&2
  printf '%s\n' "${artifacts[@]}" >&2
  exit 1
fi
for artifact in "${artifacts[@]}"; do
  [[ -f "$artifact" ]] || { echo "Missing artifact: $artifact" >&2; exit 1; }
done

python scripts/score_validation_only.py "${artifacts[@]}" \
  --data "$THE_WELL_DATA_DIR/active_matter" | \
  tee "$RUNTIME_DIR/geometry-ablation-validation-scores.txt"

sha256sum "${artifacts[@]}" \
  > "$RUNTIME_DIR/geometry-ablation-artifact-sha256.txt"

