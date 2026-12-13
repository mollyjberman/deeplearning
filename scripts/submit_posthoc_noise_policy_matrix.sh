#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${POSTHOC_NOISE_MANIFEST:-$RUNTIME_DIR/posthoc-noise-policy-jobs.tsv}
SCORE_OUTPUT=${POSTHOC_NOISE_SCORE_OUTPUT:-$RUNTIME_DIR/posthoc-noise-policy-validation-scores.txt}
HASH_OUTPUT=${POSTHOC_NOISE_HASH_OUTPUT:-$RUNTIME_DIR/posthoc-noise-policy-artifact-sha256.txt}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts" "$RUNTIME_DIR/diagnostics"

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

for policy in clean ctx0p1-tgt0; do
  for method in site-vicreg vicreg hierarchical; do
    artifact="$RUNTIME_DIR/artifacts/posthoc-noise-${policy}-${method}-s42.npz"
    if [[ -e "$artifact" ]]; then
      echo "Refusing to overwrite existing artifact: $artifact" >&2
      exit 1
    fi
  done
done

commit=$(git rev-parse HEAD)
printf 'policy\tmethod\tseed\ttrain_job_id\textract_job_id\tjob_name\ttrain_steps\tresolution\tlegacy_noise_std\tcontext_noise_std\ttarget_noise_std\tartifact\tgit_commit\tselection_status\n' \
  > "$MANIFEST"

submit() {
  local policy=$1
  local context_std=$2
  local target_std=$3
  local method=$4
  local loss global_coeff local_coeff dynamic_coeff site_coeff
  local job_name train_id extract_id artifact

  case "$method" in
    site-vicreg)
      loss=hierarchical_site_vicreg
      global_coeff=1
      local_coeff=1
      dynamic_coeff=1
      site_coeff=1
      ;;
    vicreg)
      loss=vicreg
      global_coeff=0
      local_coeff=0
      dynamic_coeff=0
      site_coeff=0
      ;;
    hierarchical)
      loss=hierarchical_sigreg
      global_coeff=1
      local_coeff=1
      dynamic_coeff=1
      site_coeff=0
      ;;
    *)
      echo "Unknown method: $method" >&2
      return 2
      ;;
  esac

  job_name="posthoc-noise-${policy}-${method}-s42"
  artifact="$RUNTIME_DIR/artifacts/${job_name}.npz"
  train_id=$(sbatch --parsable --time=00:30:00 \
    --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
    --job-name="$job_name" jobs/train.slurm \
    "model.loss=$loss" "train.run_name=$job_name" \
    train.include_labels=false train.sim_coeff=2 train.std_coeff=40 train.cov_coeff=2 \
    "train.global_coeff=$global_coeff" "train.local_coeff=$local_coeff" \
    "train.dynamic_coeff=$dynamic_coeff" "train.site_vicreg_coeff=$site_coeff" \
    train.site_vicreg_scope=prediction_target train.site_vicreg_ramp_steps=0 \
    train.dynamic_type=variance train.noise_std=0 \
    "train.context_noise_std=$context_std" "train.target_noise_std=$target_std" \
    train.seed=42 train.num_epochs=1 +train.steps=160 +train.val_steps=20 \
    train.batch_size=8 train.target_global_batch_size=8 \
    train.report_every=20 train.save_every=1 train.save_every_steps=40 \
    train.num_slices=64 train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 train.num_dynamic_samples=256 \
    dataset.resolution=224)
  train_id=${train_id%%;*}

  extract_id=$(sbatch --parsable --time=00:30:00 \
    --dependency="afterok:$train_id" \
    --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
    --job-name="extract-${job_name}" jobs/extract_embeddings.slurm \
    "$method" "$train_id" "$job_name" "posthoc-noise-$policy" 42)
  extract_id=${extract_id%%;*}

  printf '%s\t%s\t42\t%s\t%s\t%s\t160\t224\t0\t%s\t%s\t%s\t%s\tposthoc_not_selection\n' \
    "$policy" "$method" "$train_id" "$extract_id" "$job_name" \
    "$context_std" "$target_std" "$artifact" "$commit" >> "$MANIFEST"
  echo "Submitted $policy / $method: train $train_id, extract $extract_id"
  EXTRACT_IDS+=("$extract_id")
}

EXTRACT_IDS=()
for policy_spec in "clean 0 0" "ctx0p1-tgt0 0.1 0"; do
  read -r policy context_std target_std <<< "$policy_spec"
  for method in site-vicreg vicreg hierarchical; do
    submit "$policy" "$context_std" "$target_std" "$method"
  done
done

if [[ "${#EXTRACT_IDS[@]}" -ne 6 ]]; then
  echo "Expected six extraction jobs, found ${#EXTRACT_IDS[@]}" >&2
  exit 1
fi
dependency=$(IFS=:; echo "${EXTRACT_IDS[*]}")
score_id=$(sbatch --parsable --dependency="afterok:$dependency" \
  --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
  --job-name=score-posthoc-noise-policy jobs/score_posthoc_noise_policy.slurm)
score_id=${score_id%%;*}
diagnostic_id=$(sbatch --parsable --dependency="afterok:$dependency" \
  --export="ALL,EXPECTED_GIT_COMMIT=$commit" \
  --job-name=diagnose-posthoc-noise-policy jobs/diagnose_posthoc_noise_policy.slurm)
diagnostic_id=${diagnostic_id%%;*}

cat "$MANIFEST"
echo "Validation scoring job: $score_id"
echo "Label-free diagnostics job: $diagnostic_id"
echo "POST-HOC ONLY: these results cannot alter the frozen audit submission."
echo "No protected-test data or scorer is used by this workflow."
