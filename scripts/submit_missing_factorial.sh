#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${MISSING_FACTORIAL_MANIFEST:-$RUNTIME_DIR/missing-factorial-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"
if [[ -e "$MANIFEST" ]]; then
  echo "Missing-factorial manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi
printf 'method\ttrain_job_id\textract_job_id\tglobal\tlocal\tdynamic\tseed\tsteps\tgit_commit\n' > "$MANIFEST"

submit() {
  local method=$1
  local local_coeff=$2
  local dynamic_coeff=$3
  local job_name="factorial-${method}-s42"
  local train_id extract_id
  train_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_sigreg \
    train.run_name="$job_name" \
    train.global_coeff=0 \
    "train.local_coeff=$local_coeff" \
    "train.dynamic_coeff=$dynamic_coeff" \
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
  train_id=${train_id%%;*}
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_id" \
    --job-name="extract-${method}-s42" \
    jobs/extract_embeddings.slurm "$method" "$train_id" "$job_name" factorial 42)
  extract_id=${extract_id%%;*}
  printf '%s\t%s\t%s\t0\t%s\t%s\t42\t160\t%s\n' \
    "$method" "$train_id" "$extract_id" "$local_coeff" "$dynamic_coeff" \
    "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted $method: train $train_id, extract $extract_id"
}

submit hier-local-only 1 0
submit hier-local-dynamic 1 1

echo "Manifest: $MANIFEST"
echo "The previously completed dynamic-only artifact remains the third missing cell."
