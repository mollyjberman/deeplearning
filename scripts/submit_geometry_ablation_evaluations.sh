#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${GEOMETRY_ABLATION_MANIFEST:-$RUNTIME_DIR/geometry-ablation-jobs.tsv}
EVAL_MANIFEST=${GEOMETRY_ABLATION_EVAL_MANIFEST:-$RUNTIME_DIR/geometry-ablation-evaluation-jobs.tsv}

cd "$PROJECT_DIR"
mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/artifacts" "$RUNTIME_DIR/diagnostics"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Missing geometry ablation manifest: $MANIFEST" >&2
  exit 1
fi
if [[ -e "$EVAL_MANIFEST" ]]; then
  echo "Geometry ablation evaluation manifest already exists; refusing duplicate submission." >&2
  echo "$EVAL_MANIFEST" >&2
  exit 1
fi

printf 'method\tseed\ttrain_job_id\ttrain_job_name\textract_job_id\tartifact\tcheckpoint\ttrain_steps\n' \
  > "$EVAL_MANIFEST"
extract_ids=()

while IFS=$'\t' read -r method train_job_id train_job_name seed steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  extract_id=$(sbatch --parsable \
    --dependency="afterok:$train_job_id" \
    --job-name="extract-ablation-${method}" \
    jobs/extract_embeddings.slurm \
    "$method" "$train_job_id" "$train_job_name" ablation)
  extract_id=${extract_id%%;*}
  extract_ids+=("$extract_id")
  artifact="$RUNTIME_DIR/artifacts/ablation-${method}-s42.npz"
  checkpoint="$RUNTIME_DIR/checkpoints/${train_job_name}-${train_job_id}/checkpoint-$(printf '%09d' "$steps").pt"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$method" "$seed" "$train_job_id" "$train_job_name" "$extract_id" \
    "$artifact" "$checkpoint" "$steps" >> "$EVAL_MANIFEST"
  echo "Geometry extraction for $method: job $extract_id"
done < "$MANIFEST"

if [[ "${#extract_ids[@]}" -ne 6 ]]; then
  echo "Expected six geometry ablation rows, found ${#extract_ids[@]}" >&2
  exit 1
fi

dependency=$(IFS=:; echo "${extract_ids[*]}")
score_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=score-geometry-ablation \
  jobs/score_geometry_ablation.slurm)
score_id=${score_id%%;*}
diagnostic_id=$(sbatch --parsable \
  --dependency="afterok:$dependency" \
  --job-name=diagnose-geometry-ablation \
  jobs/diagnose_geometry_ablation.slurm)
diagnostic_id=${diagnostic_id%%;*}

echo "Geometry validation scoring job: $score_id"
echo "Geometry diagnostics job: $diagnostic_id"
echo "Geometry evaluation manifest: $EVAL_MANIFEST"
echo "No test scores are requested by this workflow."

