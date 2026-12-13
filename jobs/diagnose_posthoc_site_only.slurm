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
MANIFEST=${POSTHOC_SITE_ONLY_MANIFEST:-$RUNTIME_DIR/posthoc-site-only-confirmation-jobs.tsv}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/diagnostics"

if [[ -n "${EXPECTED_GIT_COMMIT:-}" && "$(git rev-parse HEAD)" != "$EXPECTED_GIT_COMMIT" ]]; then
  echo "Git commit changed after submission; refusing mixed-code diagnostics." >&2
  exit 3
fi

count=0
while IFS=$'\t' read -r method seed train_id extract_id job_name steps resolution \
  artifact checkpoint commit selection_status; do
  [[ "$method" == "method" ]] && continue
  count=$((count + 1))
  python scripts/compute_diagnostics.py \
    "$artifact" \
    --output "$RUNTIME_DIR/diagnostics/posthoc-site-only-s${seed}-val.json" \
    --method posthoc-site-only \
    --seed "$seed" \
    --split val \
    --checkpoint "$checkpoint" \
    --step "$steps"
done < "$MANIFEST"

if [[ "$count" -ne 3 ]]; then
  echo "Expected three Site-VICReg-only rows, found $count" >&2
  exit 1
fi
