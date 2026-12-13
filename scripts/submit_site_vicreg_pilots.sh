#!/bin/bash
set -euo pipefail
PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SITE_VICREG_MANIFEST:-$RUNTIME_DIR/site-vicreg-pilot-jobs.tsv}
cd "$PROJECT_DIR"
if [[ -e "$MANIFEST" ]]; then
  echo "Site-VICReg manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi
printf 'coefficient\ttrain_job_id\textract_job_id\tseed\tsteps\tgit_commit\n' > "$MANIFEST"
for coefficient in 0.1 0.5 1.0; do
  label=${coefficient//./p}
  job_name="pilot-site-vicreg-${label}-s42"
  train_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_site_vicreg "train.run_name=$job_name" \
    train.global_coeff=1 train.local_coeff=1 train.dynamic_coeff=1 \
    "train.site_vicreg_coeff=$coefficient" train.dynamic_type=variance \
    train.seed=42 train.num_epochs=1 +train.steps=160 +train.val_steps=20 \
    train.batch_size=8 train.target_global_batch_size=8 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    train.report_every=20 train.save_every=1 train.save_every_steps=40 \
    dataset.resolution=224)
  train_id=${train_id%%;*}
  extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
    --job-name="extract-site-vicreg-${label}-s42" \
    jobs/extract_embeddings.slurm "site-vicreg-${label}" "$train_id" \
    "$job_name" site-vicreg 42)
  extract_id=${extract_id%%;*}
  printf '%s\t%s\t%s\t42\t160\t%s\n' "$coefficient" "$train_id" \
    "$extract_id" "$(git rev-parse HEAD)" >> "$MANIFEST"
done
cat "$MANIFEST"
