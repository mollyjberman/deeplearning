#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${DUAL_HEAD_MANIFEST:-$RUNTIME_DIR/dual-head-pilot-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"
if [[ -e "$MANIFEST" ]]; then
  echo "Dual-head manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi

job_name=pilot-dual-head-s42
train_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
  model.loss=dual_head \
  train.run_name="$job_name" \
  train.global_coeff=1 \
  train.dynamic_coeff=1 \
  train.dynamic_type=variance \
  train.dual_head_dim=64 \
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
  train.num_dynamic_samples=256 \
  dataset.resolution=224)
train_id=${train_id%%;*}

printf 'kind\tjob_id\tjob_name\tview\tseed\tsteps\tgit_commit\n' > "$MANIFEST"
printf 'train\t%s\t%s\t-\t42\t160\t%s\n' \
  "$train_id" "$job_name" "$(git rev-parse HEAD)" >> "$MANIFEST"

for view in global dynamic concat; do
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_id" \
    --job-name="extract-dual-${view}-s42" \
    jobs/extract_embeddings.slurm \
    "dual-${view}" "$train_id" "$job_name" dual-head 42 "$view")
  extract_id=${extract_id%%;*}
  printf 'extract\t%s\t%s\t%s\t42\t160\t%s\n' \
    "$extract_id" "extract-dual-${view}-s42" "$view" \
    "$(git rev-parse HEAD)" >> "$MANIFEST"
done

echo "Dual-head pilot training job: $train_id"
echo "Manifest: $MANIFEST"
echo "Extraction jobs wait for successful training; validation scoring remains manual."
