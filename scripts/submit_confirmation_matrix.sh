#!/bin/bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/submit_confirmation_matrix.sh PLAN.tsv [--submit]

PLAN.tsv must contain exactly two data rows with these tab-separated columns:
method  loss  global_coeff  local_coeff  dynamic_coeff

Without --submit, this validates the plan and prints the six jobs that would
be created.  --submit is deliberately required to spend GPU allocation.
EOF
}

if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
  usage >&2
  exit 2
fi

PLAN=$1
MODE=${2:-}
if [[ -n "$MODE" && "$MODE" != "--submit" ]]; then
  usage >&2
  exit 2
fi
if [[ ! -f "$PLAN" ]]; then
  echo "Missing confirmation plan: $PLAN" >&2
  exit 1
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${NYU_PROJECT_DIR:-$(dirname "$SCRIPT_DIR")}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${CONFIRMATION_MANIFEST:-$RUNTIME_DIR/confirmation-jobs.tsv}
rows=()
while IFS= read -r row; do
  rows+=("$row")
done < <(awk -F '\t' 'NR > 1 && NF {print}' "$PLAN")

if [[ "${#rows[@]}" -ne 2 ]]; then
  echo "Expected exactly two confirmation methods; found ${#rows[@]}." >&2
  exit 1
fi
if [[ "$(head -1 "$PLAN")" != $'method\tloss\tglobal_coeff\tlocal_coeff\tdynamic_coeff' ]]; then
  echo "Unexpected plan header." >&2
  exit 1
fi

cd "$PROJECT_DIR"
if [[ "$MODE" == "--submit" ]]; then
  if [[ -e "$MANIFEST" ]]; then
    echo "Confirmation manifest already exists; refusing duplicate submission: $MANIFEST" >&2
    exit 1
  fi
  mkdir -p "$RUNTIME_DIR/logs"
  printf 'method\tseed\tjob_id\tjob_name\ttrain_steps\tresolution\tgit_commit\n' > "$MANIFEST"
fi

for row in "${rows[@]}"; do
  IFS=$'\t' read -r method loss global_coeff local_coeff dynamic_coeff <<< "$row"
  if [[ -z "$method" || -z "$loss" ]]; then
    echo "Method and loss must be nonempty: $row" >&2
    exit 1
  fi
  for seed in 42 43 44; do
    job_name="confirm-${method}-s${seed}"
    args=(
      --job-name="$job_name" jobs/train.slurm
      "model.loss=$loss"
      "train.run_name=$job_name"
      "train.global_coeff=$global_coeff"
      "train.local_coeff=$local_coeff"
      "train.dynamic_coeff=$dynamic_coeff"
      train.dynamic_type=variance
      "train.seed=$seed"
      train.num_epochs=4
      +train.max_steps=5000
      +train.val_steps=20
      train.batch_size=8
      train.target_global_batch_size=8
      train.lr_scheduler_warmup_epochs=0
      +train.lr_scheduler_warmup_steps=100
      train.report_every=100
      train.save_every=1
      train.save_every_steps=500
      train.num_slices=64
      train.sigreg_slice_chunk_size=16
      train.num_local_samples=256
      train.num_dynamic_samples=256
      dataset.resolution=224
    )
    if [[ "$MODE" == "--submit" ]]; then
      job_id=$(sbatch --parsable "${args[@]}")
      job_id=${job_id%%;*}
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$method" "$seed" "$job_id" "$job_name" 5000 224 "$(git rev-parse HEAD)" \
        >> "$MANIFEST"
      echo "Submitted $method seed $seed as job $job_id"
    else
      printf 'DRY RUN: %s seed %s -> %s (5000 updates, 100-update warmup)\n' \
        "$method" "$seed" "$job_name"
    fi
  done
done

if [[ "$MODE" == "--submit" ]]; then
  echo "Confirmation manifest: $MANIFEST"
else
  echo "Validated only. Re-run with --submit after freezing the ablation winner."
fi
