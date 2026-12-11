#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SHORT_MANIFEST:-$RUNTIME_DIR/short-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs"

printf 'method\tjob_id\tjob_name\tseed\ttrain_steps\tresolution\tgit_commit\n' > "$MANIFEST"

submit() {
  local method=$1
  local loss=$2
  shift 2
  local job_name="short-${method}-s42"
  local job_id
  job_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    "model.loss=$loss" \
    "train.run_name=$job_name" \
    train.seed=42 \
    train.num_epochs=1 \
    +train.steps=160 \
    +train.val_steps=20 \
    train.batch_size=8 \
    train.target_global_batch_size=8 \
    train.report_every=20 \
    train.save_every=1 \
    train.save_every_steps=40 \
    train.num_slices=64 \
    train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 \
    train.num_dynamic_samples=256 \
    dataset.resolution=224 \
    "$@")
  job_id=${job_id%%;*}
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$method" "$job_id" "$job_name" 42 160 224 "$(git rev-parse HEAD)" >> "$MANIFEST"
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

echo "Short-run manifest: $MANIFEST"
echo "These are matched short scientific runs, not smoke tests or final full-budget results."
echo "Monitor with: scripts/training_status.sh"
