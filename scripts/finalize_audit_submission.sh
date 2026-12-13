#!/bin/bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 /path/to/FROZEN-VALIDATED-ARTIFACT.npz" >&2
  exit 2
fi

SOURCE=$1
PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
SUBMISSION_DIR="$RUNTIME_DIR/submission"
DESTINATION="$SUBMISSION_DIR/audit.npz"
OUTPUT="$SUBMISSION_DIR/audit-test-output.txt"
HASHES="$SUBMISSION_DIR/audit-sha256.txt"
EXPECTED_SOURCE=${FROZEN_ARTIFACT_PATH:-$RUNTIME_DIR/frozen-candidate/site-vicreg-s44.npz}

if [[ ! -f "$SOURCE" ]]; then
  echo "Selected artifact does not exist: $SOURCE" >&2
  exit 1
fi
if [[ "$(readlink -f "$SOURCE")" != "$(readlink -f "$EXPECTED_SOURCE")" ]]; then
  echo "Refusing a source other than the frozen seed-44 artifact." >&2
  echo "Expected: $EXPECTED_SOURCE" >&2
  echo "Received: $SOURCE" >&2
  exit 1
fi
if [[ ! -f "$PROJECT_DIR/deliverables/FROZEN_SELECTION.md" ]]; then
  echo "Frozen selection record is missing." >&2
  exit 1
fi
if [[ -e "$DESTINATION" || -e "$OUTPUT" ]]; then
  echo "Audit final submission output already exists; refusing to overwrite it." >&2
  echo "Review $SUBMISSION_DIR before taking any further test-scoring action." >&2
  exit 1
fi

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"

./scripts/verify_official_scorer.sh
mkdir -p "$SUBMISSION_DIR"
cp "$SOURCE" "$DESTINATION"

python score.py --test "$DESTINATION" \
  --data "$THE_WELL_DATA_DIR/active_matter" | tee "$OUTPUT"

if ! grep -q '^receipt audit\.npz' "$OUTPUT"; then
  echo "The official scorer did not print the expected audit.npz receipt." >&2
  exit 1
fi

sha256sum "$DESTINATION" score.py > "$HASHES"
echo "Final Brightspace artifact: $DESTINATION"
echo "Saved test output: $OUTPUT"
echo "Saved hashes: $HASHES"
