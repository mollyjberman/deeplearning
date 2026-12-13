#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${RESEARCH_MANIFEST:-$RUNTIME_DIR/research-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs"
printf 'method\tjob_id\tjob_name\tseed\ttrain_steps\tresolution\tnoise_std\tgit_commit\n' > "$MANIFEST"

submit() {
  local method=$1
  local loss=$2
  local noise=$3
  shift 3
  local job_name="research-${method}-s42"
  local job_id
  job_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    "model.loss=$loss" \
    "train.run_name=$job_name" \
    "train.noise_std=$noise" \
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
    dataset.resolution=224 \
    "$@")
  job_id=${job_id%%;*}
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$method" "$job_id" "$job_name" 42 160 224 "$noise" "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted $method as job $job_id"
}

submit slow-fast-01 slow_fast_svreg 1.0 \
  train.slow_fraction=0.25 train.slow_coeff=0.1 \
  train.fast_coeff=1 train.svreg_coeff=1
submit slow-fast-1 slow_fast_svreg 1.0 \
  train.slow_fraction=0.25 train.slow_coeff=1 \
  train.fast_coeff=1 train.svreg_coeff=1
submit flow-aligned flow_aligned 0.0 \
  train.velocity_start_channel=1 train.flow_scale=1 \
  train.flow_coeff=1 train.svreg_coeff=1
submit innovation-noisy difference_innovation 1.0 \
  train.innovation_coeff=1 train.svreg_coeff=1
submit innovation-clean difference_innovation 0.0 \
  train.innovation_coeff=1 train.svreg_coeff=1

echo "Research manifest: $MANIFEST"
echo "These exploratory runs use the same seed, resolution, and update budget as the short matrix."
