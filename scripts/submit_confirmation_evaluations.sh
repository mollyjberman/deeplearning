#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${CONFIRMATION_MANIFEST:-$RUNTIME_DIR/confirmation-jobs.tsv}
EVAL_MANIFEST=${CONFIRMATION_EVAL_MANIFEST:-$RUNTIME_DIR/confirmation-evaluation-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts" "$RUNTIME_DIR/diagnostics"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing confirmation manifest: $MANIFEST" >&2
  exit 1
fi
if [[ -e "$EVAL_MANIFEST" ]]; then
  echo "Confirmation evaluation manifest already exists; refusing duplicate submission." >&2
  echo "$EVAL_MANIFEST" >&2
  exit 1
fi

expected_header=$'method\tseed\tjob_id\tjob_name\ttrain_steps\tresolution\tgit_commit'
if [[ "$(head -1 "$MANIFEST")" != "$expected_header" ]]; then
  echo "Unexpected confirmation manifest header." >&2
  exit 1
fi

printf 'method\tseed\ttrain_job_id\ttrain_job_name\textract_job_id\tartifact\tcheckpoint\ttrain_steps\n' \
  > "$EVAL_MANIFEST"
extract_ids=()

while IFS=$'\t' read -r method seed train_job_id train_job_name steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  artifact="$RUNTIME_DIR/artifacts/confirmation-${method}-s${seed}.npz"
  checkpoint="$RUNTIME_DIR/checkpoints/${train_job_name}-${train_job_id}/checkpoint-$(printf '%09d' "$steps").pt"
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_job_id" \
    --job-name="extract-confirm-${method}-s${seed}" \
    jobs/extract_embeddings.slurm \
    "$method" "$train_job_id" "$train_job_name" confirmation "$seed")
  extract_id=${extract_id%%;*}
  extract_ids+=("$extract_id")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$method" "$seed" "$train_job_id" "$train_job_name" "$extract_id" \
    "$artifact" "$checkpoint" "$steps" >> "$EVAL_MANIFEST"
  echo "Confirmation extraction for $method seed $seed: job $extract_id"
done < "$MANIFEST"

if [[ "${#extract_ids[@]}" -ne 6 ]]; then
  echo "Expected six confirmation rows, found ${#extract_ids[@]}" >&2
  exit 1
fi

dependency=$(IFS=:; echo "${extract_ids[*]}")
score_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=score-confirmation \
  jobs/score_confirmation.slurm)
score_id=${score_id%%;*}
diagnostic_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=diagnose-confirmation \
  jobs/diagnose_confirmation.slurm)
diagnostic_id=${diagnostic_id%%;*}

echo "Confirmation validation scoring job: $score_id"
echo "Confirmation diagnostics job: $diagnostic_id"
echo "Confirmation evaluation manifest: $EVAL_MANIFEST"
echo "No test scores are requested by this workflow."
