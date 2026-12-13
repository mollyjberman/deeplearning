#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
MANIFEST=${POSTHOC_SITE_ONLY_MANIFEST:-$RUNTIME_DIR/posthoc-site-only-confirmation-jobs.tsv}
SCORE_OUTPUT=${POSTHOC_SITE_ONLY_SCORE_OUTPUT:-$RUNTIME_DIR/posthoc-site-only-validation-scores.txt}
HASH_OUTPUT=${POSTHOC_SITE_ONLY_HASH_OUTPUT:-$RUNTIME_DIR/posthoc-site-only-artifact-sha256.txt}

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
cd "$PROJECT_DIR"

if [[ -n "${EXPECTED_GIT_COMMIT:-}" && "$(git rev-parse HEAD)" != "$EXPECTED_GIT_COMMIT" ]]; then
  echo "Git commit changed after submission; refusing mixed-code evaluation." >&2
  exit 3
fi

artifacts=()
while IFS=$'\t' read -r method seed train_id extract_id job_name steps resolution \
  artifact checkpoint commit selection_status; do
  [[ "$method" == "method" ]] && continue
  artifacts+=("$artifact")
done < "$MANIFEST"

if [[ "${#artifacts[@]}" -ne 3 ]]; then
  echo "Expected three Site-VICReg-only artifacts, found ${#artifacts[@]}" >&2
  exit 1
fi
for artifact in "${artifacts[@]}"; do
  [[ -f "$artifact" ]] || { echo "Missing artifact: $artifact" >&2; exit 1; }
done

python - "${artifacts[@]}" <<'PY'
import sys
import numpy as np

required = {
    "X_train", "y_train", "ids_train",
    "X_val", "y_val", "ids_val", "num_frames",
}
for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as artifact:
        keys = set(artifact.files)
    missing = required - keys
    protected = {key for key in keys if key.endswith("_test")}
    if missing or protected:
        raise SystemExit(
            f"unsafe or incomplete validation artifact {path}: "
            f"missing={sorted(missing)}, protected={sorted(protected)}"
        )
PY

python scripts/score_validation_only.py "${artifacts[@]}" \
  --data "$THE_WELL_DATA_DIR/active_matter" | tee "$SCORE_OUTPUT"
sha256sum "${artifacts[@]}" > "$HASH_OUTPUT"
