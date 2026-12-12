#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SITE_VICREG_CONFIRMATION_MANIFEST:-$RUNTIME_DIR/site-vicreg-confirmation-jobs.tsv}

cd "$PROJECT_DIR"
if [[ -e "$MANIFEST" ]]; then
  echo "Site-VICReg confirmation manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"
printf 'method\tseed\ttrain_job_id\textract_job_id\tjob_name\ttrain_steps\tresolution\tgit_commit\n' > "$MANIFEST"

for seed in 42 43 44; do
  job_name="confirm-site-vicreg-1p0-s${seed}"
  train_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_site_vicreg "train.run_name=$job_name" \
    train.global_coeff=1 train.local_coeff=1 train.dynamic_coeff=1 \
    train.site_vicreg_coeff=1.0 train.dynamic_type=variance \
    "train.seed=$seed" train.num_epochs=4 +train.max_steps=5000 \
    +train.val_steps=20 train.batch_size=8 train.target_global_batch_size=8 \
    train.lr_scheduler_warmup_epochs=0 +train.lr_scheduler_warmup_steps=100 \
    train.report_every=100 train.save_every=1 train.save_every_steps=500 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    dataset.resolution=224)
  train_id=${train_id%%;*}

  extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
    --job-name="extract-confirm-site-vicreg-1p0-s${seed}" \
    jobs/extract_embeddings.slurm site-vicreg-1p0 "$train_id" \
    "$job_name" confirmation "$seed")
  extract_id=${extract_id%%;*}

  printf 'site-vicreg-1p0\t%s\t%s\t%s\t%s\t5000\t224\t%s\n' \
    "$seed" "$train_id" "$extract_id" "$job_name" "$(git rev-parse HEAD)" \
    >> "$MANIFEST"
  echo "Submitted Site-VICReg 1.0 seed $seed: train $train_id, extract $extract_id"
done

echo "Manifest: $MANIFEST"
echo "Only validation embeddings are scheduled; this workflow does not access test data."
