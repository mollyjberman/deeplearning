#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${GEOMETRY_ABLATION_MANIFEST:-$RUNTIME_DIR/geometry-ablation-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs"

if [[ -e "$MANIFEST" ]]; then
  echo "Geometry ablation manifest already exists; refusing duplicate submission." >&2
  echo "$MANIFEST" >&2
  exit 1
fi

printf 'method\tjob_id\tjob_name\tseed\ttrain_steps\tresolution\tgit_commit\n' > "$MANIFEST"

submit() {
  local method=$1
  local loss=$2
  local global=$3
  local local_coeff=$4
  local dynamic=$5
  local job_name="ablation-${method}-s42"
  local job_id
  job_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    "model.loss=$loss" \
    "train.run_name=$job_name" \
    "train.global_coeff=$global" \
    "train.local_coeff=$local_coeff" \
    "train.dynamic_coeff=$dynamic" \
    train.dynamic_type=variance \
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
    dataset.resolution=224)
  job_id=${job_id%%;*}
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$method" "$job_id" "$job_name" 42 160 224 "$(git rev-parse HEAD)" \
    >> "$MANIFEST"
  echo "Submitted $method as job $job_id"
}

# The existing hierarchical (1,1,1) seed-42 run remains the reference and is
# intentionally not resubmitted here.
submit hier-global5 hierarchical_sigreg 5 1 1
submit hier-global-only hierarchical_sigreg 1 0 0
submit hier-global-local hierarchical_sigreg 1 1 0
submit hier-global-dynamic hierarchical_sigreg 1 0 1
submit hybrid-111 hierarchical_hybrid 1 1 1
submit hybrid-global5 hierarchical_hybrid 5 1 1

echo "Geometry ablation manifest: $MANIFEST"
echo "These are matched short validation experiments; no test score is requested."

