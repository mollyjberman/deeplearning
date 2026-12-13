#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SHORT_MANIFEST:-$RUNTIME_DIR/short-jobs.tsv}
EVAL_MANIFEST=${SHORT_EVAL_MANIFEST:-$RUNTIME_DIR/short-evaluation-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing short-run manifest: $MANIFEST" >&2
  exit 1
fi

printf 'method\ttrain_job_id\textract_job_id\tartifact\n' > "$EVAL_MANIFEST"
extract_ids=()

while IFS=$'\t' read -r method train_job_id train_job_name seed steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_job_id" \
    --job-name="extract-${method}" \
    jobs/extract_embeddings.slurm "$method" "$train_job_id" "$train_job_name")
  extract_id=${extract_id%%;*}
  extract_ids+=("$extract_id")
  printf '%s\t%s\t%s\t%s\n' \
    "$method" "$train_job_id" "$extract_id" \
    "$RUNTIME_DIR/artifacts/short-${method}-s42.npz" >> "$EVAL_MANIFEST"
  echo "Extraction for $method will run as job $extract_id after training job $train_job_id"
done < "$MANIFEST"

if [[ "${#extract_ids[@]}" -ne 5 ]]; then
  echo "Expected five training rows, found ${#extract_ids[@]}" >&2
  exit 1
fi

dependency=$(IFS=:; echo "${extract_ids[*]}")
score_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=score-short \
  jobs/score_short.slurm)
score_id=${score_id%%;*}

echo "Official validation scoring will run as job $score_id after all extractions."
echo "Evaluation manifest: $EVAL_MANIFEST"
echo "No test scores are requested by this workflow."
