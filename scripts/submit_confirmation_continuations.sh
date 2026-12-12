#!/bin/bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/submit_confirmation_continuations.sh SOURCE_MANIFEST [--submit]

Resume each confirmation run from its highest checkpoint under the corrected
global 5,000-step budget. Without --submit, validate and print the six planned
continuations. The new manifest is written to confirmation-continuation-jobs.tsv.
EOF
}

if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
  usage >&2
  exit 2
fi

SOURCE_MANIFEST=$1
MODE=${2:-}
if [[ -n "$MODE" && "$MODE" != "--submit" ]]; then
  usage >&2
  exit 2
fi
if [[ ! -f "$SOURCE_MANIFEST" ]]; then
  echo "Missing source manifest: $SOURCE_MANIFEST" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${NYU_PROJECT_DIR:-$(dirname "$SCRIPT_DIR")}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${CONFIRMATION_CONTINUATION_MANIFEST:-$RUNTIME_DIR/confirmation-continuation-jobs.tsv}
expected_header=$'method\tseed\tjob_id\tjob_name\ttrain_steps\tresolution\tgit_commit'

if [[ "$(head -1 "$SOURCE_MANIFEST")" != "$expected_header" ]]; then
  echo "Unexpected confirmation manifest header." >&2
  exit 1
fi
if [[ "$MODE" == "--submit" && -e "$MANIFEST" ]]; then
  echo "Continuation manifest already exists; refusing duplicate submission: $MANIFEST" >&2
  exit 1
fi

cd "$PROJECT_DIR"
if [[ "$MODE" == "--submit" ]]; then
  printf '%s\n' "$expected_header" > "$MANIFEST"
fi

count=0
while IFS=$'\t' read -r method seed old_job_id job_name steps resolution commit; do
  [[ "$method" == "method" ]] && continue
  old_run_dir="$RUNTIME_DIR/checkpoints/${job_name}-${old_job_id}"
  checkpoint=$(find "$old_run_dir" -maxdepth 1 -type f \
    -name 'checkpoint-*.pt' -print 2>/dev/null | sort | tail -1)
  if [[ -z "$checkpoint" ]]; then
    echo "No checkpoint found for $method seed $seed in $old_run_dir" >&2
    exit 1
  fi

  count=$((count + 1))
  if [[ "$MODE" != "--submit" ]]; then
    echo "DRY RUN: $method seed $seed resumes $checkpoint to global step 5000"
    continue
  fi

  job_id=$(sbatch --parsable \
    --job-name="$job_name" \
    --export="ALL,TRAIN_RESUME_FROM=$checkpoint" \
    jobs/train.slurm \
    "model.loss=$( [[ "$method" == "vicreg" ]] && echo vicreg || echo hierarchical_sigreg )" \
    "train.run_name=$job_name" \
    "train.global_coeff=$( [[ "$method" == "vicreg" ]] && echo 0 || echo 1 )" \
    "train.local_coeff=$( [[ "$method" == "vicreg" ]] && echo 0 || echo 1 )" \
    "train.dynamic_coeff=$( [[ "$method" == "vicreg" ]] && echo 0 || echo 1 )" \
    train.dynamic_type=variance \
    "train.seed=$seed" \
    train.num_epochs=4 \
    +train.max_steps=5000 \
    +train.val_steps=20 \
    train.batch_size=8 \
    train.target_global_batch_size=8 \
    train.lr_scheduler_warmup_epochs=0 \
    +train.lr_scheduler_warmup_steps=100 \
    train.report_every=100 \
    train.save_every=1 \
    train.save_every_steps=500 \
    train.num_slices=64 \
    train.sigreg_slice_chunk_size=16 \
    train.num_local_samples=256 \
    train.num_dynamic_samples=256 \
    dataset.resolution=224)
  job_id=${job_id%%;*}
  printf '%s\t%s\t%s\t%s\t5000\t224\t%s\n' \
    "$method" "$seed" "$job_id" "$job_name" "$(git rev-parse HEAD)" >> "$MANIFEST"
  echo "Submitted continuation for $method seed $seed as job $job_id"
done < "$SOURCE_MANIFEST"

if [[ "$count" -ne 6 ]]; then
  echo "Expected six confirmation rows; found $count." >&2
  exit 1
fi

if [[ "$MODE" == "--submit" ]]; then
  echo "Continuation manifest: $MANIFEST"
else
  echo "Validated only. Re-run with --submit after all six source runs finish."
fi
