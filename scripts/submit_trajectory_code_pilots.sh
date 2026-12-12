#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${TRAJECTORY_CODE_MANIFEST:-$RUNTIME_DIR/trajectory-code-pilot-jobs.tsv}
cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"
if [[ -e "$MANIFEST" ]]; then
  echo "Trajectory-code manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi
printf 'mode\ttrain_job_id\tbase_extract\tcode_extract\tconcat_extract\tseed\tsteps\tgit_commit\n' > "$MANIFEST"

for mode in correct shuffled none; do
  job_name="pilot-trajectory-${mode}-s42"
  train_id=$(sbatch --parsable --job-name="$job_name" jobs/train.slurm \
    "model.loss=trajectory_code_${mode}" \
    "train.run_name=$job_name" \
    train.trajectory_group_size=2 \
    train.trajectory_code_dim=32 \
    train.bcs_coeff=1 train.std_coeff=1 train.cov_coeff=1 \
    train.seed=42 train.num_epochs=1 +train.steps=160 +train.val_steps=20 \
    train.batch_size=8 train.target_global_batch_size=8 \
    train.report_every=20 train.save_every=1 train.save_every_steps=40 \
    dataset.resolution=224)
  train_id=${train_id%%;*}
  ids=()
  for view in base trajectory_code trajectory_concat; do
    label=${view#trajectory_}
    extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
      --job-name="extract-trajectory-${mode}-${label}-s42" \
      jobs/extract_embeddings.slurm "trajectory-${mode}-${label}" \
      "$train_id" "$job_name" trajectory 42 "$view")
    ids+=("${extract_id%%;*}")
  done
  printf '%s\t%s\t%s\t%s\t%s\t42\t160\t%s\n' \
    "$mode" "$train_id" "${ids[0]}" "${ids[1]}" "${ids[2]}" \
    "$(git rev-parse HEAD)" >> "$MANIFEST"
done

cat "$MANIFEST"
echo "No test scores are requested; score the nine artifacts on validation only."
