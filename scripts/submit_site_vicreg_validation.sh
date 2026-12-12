#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${SITE_VICREG_CONFIRMATION_MANIFEST:-$RUNTIME_DIR/site-vicreg-confirmation-jobs.tsv}
EVAL_MANIFEST=${SITE_VICREG_VALIDATION_MANIFEST:-$RUNTIME_DIR/site-vicreg-validation-jobs.tsv}

cd "$PROJECT_DIR"
[[ -f "$MANIFEST" ]] || { echo "Missing confirmation manifest: $MANIFEST" >&2; exit 1; }
[[ ! -e "$EVAL_MANIFEST" ]] || { echo "Validation manifest already exists: $EVAL_MANIFEST" >&2; exit 1; }

printf 'seed\ttrain_job_id\textract_job_id\tartifact\n' > "$EVAL_MANIFEST"
while IFS=$'\t' read -r method seed train_id old_extract_id job_name steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  extract_id=$(sbatch --parsable --dependency="afterok:$train_id" \
    --job-name="extract-val-site-vicreg-s${seed}" \
    jobs/extract_validation_embeddings.slurm "$train_id" "$job_name" "$seed")
  extract_id=${extract_id%%;*}
  artifact="$RUNTIME_DIR/validation-artifacts/confirmation-site-vicreg-1p0-s${seed}.npz"
  printf '%s\t%s\t%s\t%s\n' "$seed" "$train_id" "$extract_id" "$artifact" >> "$EVAL_MANIFEST"
  echo "Submitted train/validation-only extraction for seed $seed: $extract_id"
done < "$MANIFEST"

echo "Manifest: $EVAL_MANIFEST"
echo "These jobs do not open the test split."
