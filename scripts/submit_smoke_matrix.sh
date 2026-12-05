#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SMOKE_MANIFEST:-$RUNTIME_DIR/smoke-jobs.tsv}
CONFIG=configs/train_activematter_fall26.yaml
SUBSET=configs/subsets/active_matter_smoke.json

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs"

printf 'method\tjob_id\tjob_name\tgit_commit\n' > "$MANIFEST"

submit() {
  local method=$1
  local loss=$2
  shift 2
  local job_name="smoke-${method}"
  local job_id
  job_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    "model.loss=$loss" \
    "train.run_name=$job_name" \
    train.seed=42 \
    train.num_epochs=1 \
    +train.steps=8 \
    +train.val_steps=2 \
    train.batch_size=8 \
    train.target_global_batch_size=8 \
    train.report_every=2 \
    train.save_every=1 \
    train.save_every_steps=4 \
    train.num_slices=16 \
    train.sigreg_slice_chunk_size=8 \
    train.num_local_samples=128 \
    train.num_dynamic_samples=128 \
    dataset.resolution=64 \
    +dataset.subset_config_path="$SUBSET" \
    "$@")
  printf '%s\t%s\t%s\t%s\n' \
    "$method" "$job_id" "$job_name" "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted $method as job $job_id"
}

submit prediction-only none
submit vicreg vicreg
submit legacy-sigreg legacy_sigreg
submit corrected-sigreg sigreg
submit hierarchical hierarchical_sigreg \
  train.global_coeff=1 \
  train.local_coeff=1 \
  train.dynamic_coeff=1 \
  train.dynamic_type=variance

echo "Smoke manifest: $MANIFEST"
echo "Monitor with: scripts/training_status.sh"
echo "After completion: python scripts/verify_smoke_runs.py --manifest $MANIFEST"
