#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${POSTHOC_NOISE_MANIFEST:-$RUNTIME_DIR/posthoc-noise-policy-jobs.tsv}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"

if [[ -n "${EXPECTED_GIT_COMMIT:-}" && "$(git rev-parse HEAD)" != "$EXPECTED_GIT_COMMIT" ]]; then
  echo "Git commit changed after submission; refusing mixed-code diagnostics." >&2
  exit 3
fi

mkdir -p "$RUNTIME_DIR/diagnostics"
count=0
while IFS=$'\t' read -r policy method seed train_id extract_id job_name steps resolution \
  legacy_std context_std target_std artifact commit selection_status; do
  [[ "$policy" == "policy" ]] && continue
  checkpoint="$RUNTIME_DIR/checkpoints/${job_name}-${train_id}/checkpoint-$(printf '%09d' "$steps").pt"
  output="$RUNTIME_DIR/diagnostics/posthoc-noise-${policy}-${method}-s${seed}-val.json"
  python scripts/compute_diagnostics.py "$artifact" \
    --output "$output" --method "${policy}-${method}" --seed "$seed" \
    --split val --checkpoint "$checkpoint" --step "$steps"
  count=$((count + 1))
done < "$MANIFEST"

if [[ "$count" -ne 6 ]]; then
  echo "Expected six diagnostic rows, found $count" >&2
  exit 1
fi
