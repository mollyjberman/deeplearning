#!/bin/bash
set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26
OUTPUT="$RUNTIME_DIR/frozen-candidate/site-vicreg-s44.npz"
SUBMISSION="$RUNTIME_DIR/submission/audit.npz"
cd "$PROJECT_DIR"

[[ -f deliverables/FROZEN_SELECTION.md ]] || {
  echo "Frozen selection record is missing." >&2
  exit 1
}
[[ ! -e "$OUTPUT" && ! -e "$SUBMISSION" ]] || {
  echo "A frozen or submission artifact already exists; refusing duplicate extraction." >&2
  exit 1
}

job_id=$(sbatch --parsable \
  --job-name=extract-frozen-site-s44 \
  jobs/extract_frozen_artifact.slurm)
job_id=${job_id%%;*}

manifest="$RUNTIME_DIR/frozen-artifact-job.tsv"
printf 'job_id\tmethod\tseed\tcheckpoint\toutput\n' > "$manifest"
printf '%s\tsite-vicreg-1p0\t44\t%s\t%s\n' \
  "$job_id" \
  "$RUNTIME_DIR/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt" \
  "$OUTPUT" >> "$manifest"
cat "$manifest"
