#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SITE_VICREG_BALANCE_MANIFEST:-$RUNTIME_DIR/site-vicreg-prediction-balance-jobs.tsv}
COEFFICIENTS=${SITE_VICREG_BALANCE_COEFFICIENTS:-"10 20"}

cd "$PROJECT_DIR"
if [[ -e "$MANIFEST" ]]; then
  echo "Prediction-balance manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/validation-artifacts"
printf 'prediction_coeff\tseed\ttrain_job_id\textract_job_id\tartifact\tgit_commit\n' > "$MANIFEST"

for prediction_coeff in $COEFFICIENTS; do
  if [[ "$prediction_coeff" != "10" && "$prediction_coeff" != "20" ]]; then
    echo "Unsupported prediction coefficient: $prediction_coeff" >&2
    exit 2
  fi
  job_name="pilot-site-vicreg-sim${prediction_coeff}-s42"
  train_id=$(sbatch --parsable --time=00:30:00 \
    --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_site_vicreg "train.run_name=$job_name" \
    "train.sim_coeff=$prediction_coeff" \
    train.global_coeff=1 train.local_coeff=1 train.dynamic_coeff=1 \
    train.site_vicreg_coeff=1.0 train.dynamic_type=variance \
    train.seed=42 train.num_epochs=1 +train.steps=160 +train.val_steps=20 \
    train.batch_size=8 train.target_global_batch_size=8 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    train.report_every=20 train.save_every=1 train.save_every_steps=40 \
    dataset.resolution=224)
  train_id=${train_id%%;*}

  artifact="$RUNTIME_DIR/validation-artifacts/site-vicreg-sim${prediction_coeff}-s42.npz"
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_id" \
    --cpus-per-task=8 \
    --mem=16G \
    --export="ALL,VALIDATION_OUTPUT=$artifact" \
    --job-name="extract-val-site-vicreg-sim${prediction_coeff}-s42-cpu" \
    jobs/extract_validation_embeddings_cpu.slurm \
    "$train_id" "$job_name" 42)
  extract_id=${extract_id%%;*}

  printf '%s\t42\t%s\t%s\t%s\t%s\n' \
    "$prediction_coeff" "$train_id" "$extract_id" "$artifact" \
    "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted prediction coefficient $prediction_coeff: train $train_id, extract $extract_id"
done

cat "$MANIFEST"
echo "Only train and validation embeddings are scheduled; test is not accessed."
