#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SITE_VICREG_SEPARATION_MANIFEST:-$RUNTIME_DIR/site-vicreg-separation-pilot-jobs.tsv}
WAIT_FOR=${SITE_VICREG_SEPARATION_WAIT_FOR:-75900:75902}

cd "$PROJECT_DIR"
if [[ -e "$MANIFEST" ]]; then
  echo "Separation-pilot manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/validation-artifacts"
printf 'variant\tseed\ttrain_job_id\textract_job_id\tartifact\tgit_commit\n' > "$MANIFEST"

submit() {
  local variant=$1
  local scope=$2
  local ramp_steps=$3
  local job_name="pilot-site-vicreg-${variant}-s42"
  local train_id extract_id artifact

  train_id=$(sbatch --parsable --time=00:30:00 \
    --dependency="afterany:$WAIT_FOR" \
    --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_site_vicreg "train.run_name=$job_name" \
    train.sim_coeff=2 train.std_coeff=40 train.cov_coeff=2 \
    train.global_coeff=1 train.local_coeff=1 train.dynamic_coeff=1 \
    train.site_vicreg_coeff=1.0 \
    "train.site_vicreg_scope=$scope" \
    "train.site_vicreg_ramp_steps=$ramp_steps" \
    train.dynamic_type=variance train.seed=42 train.num_epochs=1 \
    +train.steps=160 +train.val_steps=20 \
    train.batch_size=8 train.target_global_batch_size=8 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    train.report_every=20 train.save_every=1 train.save_every_steps=40 \
    dataset.resolution=224)
  train_id=${train_id%%;*}

  artifact="$RUNTIME_DIR/validation-artifacts/site-vicreg-${variant}-s42.npz"
  extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
    --cpus-per-task=8 --mem=16G \
    --export="ALL,VALIDATION_OUTPUT=$artifact" \
    --job-name="extract-val-site-vicreg-${variant}-s42-cpu" \
    jobs/extract_validation_embeddings_cpu.slurm \
    "$train_id" "$job_name" 42)
  extract_id=${extract_id%%;*}

  printf '%s\t42\t%s\t%s\t%s\t%s\n' \
    "$variant" "$train_id" "$extract_id" "$artifact" \
    "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted $variant: train $train_id, extract $extract_id"
}

submit encoder-only context_target 0
submit ramp100 prediction_target 100

cat "$MANIFEST"
echo "Exploratory pilots wait for jobs $WAIT_FOR; test is not accessed."
