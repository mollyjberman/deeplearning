#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${POSTHOC_SITE_ONLY_MANIFEST:-$RUNTIME_DIR/posthoc-site-only-confirmation-jobs.tsv}
SCORE_OUTPUT=${POSTHOC_SITE_ONLY_SCORE_OUTPUT:-$RUNTIME_DIR/posthoc-site-only-validation-scores.txt}
HASH_OUTPUT=${POSTHOC_SITE_ONLY_HASH_OUTPUT:-$RUNTIME_DIR/posthoc-site-only-artifact-sha256.txt}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/validation-artifacts" \
  "$RUNTIME_DIR/diagnostics"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Refusing to submit from a dirty Git worktree." >&2
  exit 1
fi
for output in "$MANIFEST" "$SCORE_OUTPUT" "$HASH_OUTPUT"; do
  if [[ -e "$output" ]]; then
    echo "Refusing to overwrite existing post-hoc output: $output" >&2
    exit 1
  fi
done
for seed in 42 43 44; do
  artifact="$RUNTIME_DIR/validation-artifacts/posthoc-site-only-s${seed}.npz"
  if [[ -e "$artifact" ]]; then
    echo "Refusing to overwrite existing artifact: $artifact" >&2
    exit 1
  fi
done

commit=$(git rev-parse HEAD)
printf 'method\tseed\ttrain_job_id\textract_job_id\tjob_name\ttrain_steps\tresolution\tartifact\tcheckpoint\tgit_commit\tselection_status\n' \
  > "$MANIFEST"

extract_ids=()
for seed in 42 43 44; do
  job_name="posthoc-site-only-s${seed}"
  artifact="$RUNTIME_DIR/validation-artifacts/${job_name}.npz"
  train_id=$(sbatch --parsable \
    --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
    --job-name="$job_name" jobs/train.slurm \
    model.loss=hierarchical_site_vicreg "train.run_name=$job_name" \
    train.include_labels=false train.sim_coeff=2 \
    train.global_coeff=0 train.local_coeff=0 train.dynamic_coeff=0 \
    train.site_vicreg_coeff=1 train.site_vicreg_scope=prediction_target \
    train.site_vicreg_ramp_steps=0 train.std_coeff=40 train.cov_coeff=2 \
    "train.seed=$seed" train.num_epochs=4 +train.max_steps=5000 \
    +train.val_steps=20 train.batch_size=8 train.target_global_batch_size=8 \
    train.lr_scheduler_warmup_epochs=0 +train.lr_scheduler_warmup_steps=100 \
    train.report_every=100 train.save_every=1 train.save_every_steps=500 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    dataset.resolution=224)
  train_id=${train_id%%;*}

  checkpoint="$RUNTIME_DIR/checkpoints/${job_name}-${train_id}/checkpoint-000005000.pt"
  extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
    --export="ALL,EXPECTED_GIT_COMMIT=$commit,VALIDATION_OUTPUT=$artifact" \
    --job-name="extract-${job_name}" jobs/extract_validation_embeddings.slurm \
    "$train_id" "$job_name" "$seed")
  extract_id=${extract_id%%;*}
  extract_ids+=("$extract_id")

  printf 'site-only\t%s\t%s\t%s\t%s\t5000\t224\t%s\t%s\t%s\tposthoc_not_selection\n' \
    "$seed" "$train_id" "$extract_id" "$job_name" "$artifact" \
    "$checkpoint" "$commit" >> "$MANIFEST"
  echo "Submitted Site-VICReg-only seed $seed: train $train_id, extract $extract_id"
done

if [[ "${#extract_ids[@]}" -ne 3 ]]; then
  echo "Expected three extraction jobs, found ${#extract_ids[@]}" >&2
  exit 1
fi
dependency=$(IFS=:; echo "${extract_ids[*]}")
score_id=$(sbatch --parsable --dependency="afterok:$dependency" \
  --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
  --job-name=score-posthoc-site-only jobs/score_posthoc_site_only.slurm)
score_id=${score_id%%;*}
diagnostic_id=$(sbatch --parsable --dependency="afterok:$dependency" \
  --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
  --job-name=diagnose-posthoc-site-only jobs/diagnose_posthoc_site_only.slurm)
diagnostic_id=${diagnostic_id%%;*}

cat "$MANIFEST"
echo "Validation scoring job: $score_id"
echo "Label-free diagnostics job: $diagnostic_id"
echo "POST-HOC ONLY: this comparator cannot alter audit.npz or the frozen selection."
echo "No protected-test data or scorer is used by this workflow."
