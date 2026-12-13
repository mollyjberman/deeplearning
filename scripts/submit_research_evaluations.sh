#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${RESEARCH_MANIFEST:-$RUNTIME_DIR/research-jobs.tsv}
EVAL_MANIFEST=${RESEARCH_EVAL_MANIFEST:-$RUNTIME_DIR/research-evaluation-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing research manifest: $MANIFEST" >&2
  exit 1
fi
if [[ -e "$EVAL_MANIFEST" ]]; then
  echo "Research evaluation manifest already exists; refusing duplicate submission." >&2
  echo "$EVAL_MANIFEST" >&2
  exit 1
fi

printf 'method\ttrain_job_id\textract_job_id\tartifact\n' > "$EVAL_MANIFEST"
extract_ids=()

while IFS=$'\t' read -r method train_job_id train_job_name seed steps resolution noise commit; do
  [[ "$method" == "method" ]] && continue
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_job_id" \
    --job-name="extract-research-${method}" \
    jobs/extract_embeddings.slurm \
    "$method" "$train_job_id" "$train_job_name" research)
  extract_id=${extract_id%%;*}
  extract_ids+=("$extract_id")
  artifact="$RUNTIME_DIR/artifacts/research-${method}-s42.npz"
  printf '%s\t%s\t%s\t%s\n' \
    "$method" "$train_job_id" "$extract_id" "$artifact" >> "$EVAL_MANIFEST"
  echo "Research extraction for $method: job $extract_id"
done < "$MANIFEST"

if [[ "${#extract_ids[@]}" -ne 5 ]]; then
  echo "Expected five research rows, found ${#extract_ids[@]}" >&2
  exit 1
fi

dependency=$(IFS=:; echo "${extract_ids[*]}")
score_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=score-research \
  jobs/score_research.slurm)
score_id=${score_id%%;*}

echo "Research validation scoring job: $score_id"
echo "Research evaluation manifest: $EVAL_MANIFEST"
echo "No test scores are requested by this workflow."
