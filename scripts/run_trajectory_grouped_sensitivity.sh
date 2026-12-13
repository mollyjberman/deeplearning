#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR=${RUNTIME_DIR:-/scratch/mjb9467/fall26}
DATA_DIR=${THE_WELL_DATA_DIR:?THE_WELL_DATA_DIR must point to The Well datasets}
OUTPUT_DIR=${TRAJECTORY_SENSITIVITY_OUTPUT_DIR:-$RUNTIME_DIR/posthoc}

mkdir -p "$OUTPUT_DIR"

python scripts/trajectory_grouped_sensitivity.py \
  --data "$DATA_DIR/active_matter" \
  --reference site-vicreg \
  --baseline vicreg \
  --baseline hierarchical \
  --artifact "site-vicreg:42=$RUNTIME_DIR/validation-artifacts/confirmation-site-vicreg-1p0-s42.npz" \
  --artifact "site-vicreg:43=$RUNTIME_DIR/validation-artifacts/confirmation-site-vicreg-1p0-s43.npz" \
  --artifact "site-vicreg:44=$RUNTIME_DIR/validation-artifacts/confirmation-site-vicreg-1p0-s44.npz" \
  --artifact "vicreg:42=$RUNTIME_DIR/artifacts/confirmation-vicreg-s42.npz" \
  --artifact "vicreg:43=$RUNTIME_DIR/artifacts/confirmation-vicreg-s43.npz" \
  --artifact "vicreg:44=$RUNTIME_DIR/artifacts/confirmation-vicreg-s44.npz" \
  --artifact "hierarchical:42=$RUNTIME_DIR/artifacts/confirmation-hierarchical-s42.npz" \
  --artifact "hierarchical:43=$RUNTIME_DIR/artifacts/confirmation-hierarchical-s43.npz" \
  --artifact "hierarchical:44=$RUNTIME_DIR/artifacts/confirmation-hierarchical-s44.npz" \
  --group-level trajectory \
  --bootstrap-draws 10000 \
  --bootstrap-seed 20261213 \
  --json-output "$OUTPUT_DIR/trajectory-grouped-sensitivity.json" \
  --markdown-output "$OUTPUT_DIR/trajectory-grouped-sensitivity.md"

sha256sum \
  "$OUTPUT_DIR/trajectory-grouped-sensitivity.json" \
  "$OUTPUT_DIR/trajectory-grouped-sensitivity.md" \
  > "$OUTPUT_DIR/trajectory-grouped-sensitivity-sha256.txt"

echo "Post-hoc trajectory-grouped sensitivity saved under $OUTPUT_DIR"
