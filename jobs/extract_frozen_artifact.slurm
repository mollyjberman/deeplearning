#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
CHECKPOINT="$RUNTIME_DIR/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt"
OUTPUT="$RUNTIME_DIR/frozen-candidate/site-vicreg-s44.npz"
HASHES="$RUNTIME_DIR/frozen-candidate/site-vicreg-s44-sha256.txt"

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

[[ -f deliverables/FROZEN_SELECTION.md ]] || {
  echo "Frozen selection record is missing." >&2
  exit 1
}
[[ -f "$CHECKPOINT" ]] || {
  echo "Frozen checkpoint is missing: $CHECKPOINT" >&2
  exit 1
}
[[ ! -e "$OUTPUT" ]] || {
  echo "Frozen artifact already exists; refusing to overwrite: $OUTPUT" >&2
  exit 1
}

./scripts/verify_official_scorer.sh
mkdir -p "$(dirname "$OUTPUT")"

python scripts/extract_embeddings.py \
  --checkpoint "$CHECKPOINT" \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "$OUTPUT" \
  --batch-size 16 \
  --num-workers 8 \
  --device cuda \
  --splits train val test

sha256sum "$CHECKPOINT" "$OUTPUT" score.py > "$HASHES"
echo "Frozen full-split artifact: $OUTPUT"
echo "Hashes: $HASHES"
