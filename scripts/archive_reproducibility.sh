#!/bin/bash
# Preserve final source, environment, job, checkpoint, artifact, and scorer evidence.
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
RUNTIME_DIR=${FALL26_RUNTIME_DIR:-/scratch/mjb9467/fall26}
OUT=${REPRO_ARCHIVE_DIR:-$RUNTIME_DIR/reproducibility}
mkdir -p "$OUT/manifests" "$OUT/source/jobs" "$OUT/source/scripts" "$OUT/log-index"
cd "$PROJECT_DIR"

git rev-parse HEAD > "$OUT/git-commit.txt"
git status --short > "$OUT/git-status.txt"
git remote -v > "$OUT/git-remotes.txt"
git log -30 --date=iso-strict --pretty=fuller > "$OUT/git-log.txt"

sha256sum score.py > "$OUT/official-scorer-sha256.txt"
sha256sum configs/train_activematter_fall26.yaml \
  jobs/train.slurm jobs/extract_embeddings.slurm \
  scripts/submit_site_vicreg_confirmation.sh \
  > "$OUT/source-sha256.txt"
cp configs/train_activematter_fall26.yaml "$OUT/source/"
cp deliverables/FROZEN_SELECTION.md "$OUT/"
cp jobs/*.slurm "$OUT/source/jobs/"
cp scripts/submit*.sh "$OUT/source/scripts/"
sha256sum jobs/*.slurm scripts/submit*.sh > "$OUT/slurm-source-sha256.txt"

find "$RUNTIME_DIR" -maxdepth 1 -type f -name '*jobs.tsv' -exec cp {} "$OUT/manifests/" \;
find "$RUNTIME_DIR/logs" -maxdepth 1 -type f \
  -printf '%f\t%s\t%TY-%Tm-%TdT%TH:%TM:%TS\n' 2>/dev/null \
  | sort > "$OUT/log-index/files.tsv"

{
  echo "generated_utc=$(date -u --iso-8601=seconds)"
  which python
  python --version
  python -c 'import torch, numpy; print("torch=" + torch.__version__); print("cuda_build=" + str(torch.version.cuda)); print("numpy=" + numpy.__version__)'
  conda --version
} > "$OUT/environment-summary.txt" 2>&1
conda env export --no-builds > "$OUT/conda-environment.yml"
python -m pip freeze > "$OUT/pip-freeze.txt"

CHECKPOINT_ROOT="$RUNTIME_DIR/checkpoints"
{
  for spec in \
    "confirm-site-vicreg-1p0-s42-75365/checkpoint-000005000.pt" \
    "confirm-site-vicreg-1p0-s43-75367/checkpoint-000005000.pt" \
    "confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt"; do
    file="$CHECKPOINT_ROOT/$spec"
    [[ -f "$file" ]] && sha256sum "$file"
  done
} > "$OUT/site-vicreg-checkpoint-sha256.txt"

find \
  "$RUNTIME_DIR/artifacts" \
  "$RUNTIME_DIR/validation-artifacts" \
  "$RUNTIME_DIR/frozen-candidate" \
  "$RUNTIME_DIR/prediction-audits" \
  "$RUNTIME_DIR/predictor-calibration" \
  -maxdepth 1 -type f \
  \( -name '*.npz' -o -name '*.json' -o -name '*.pt' \) \
  -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum \
  > "$OUT/artifact-sha256.txt"

mkdir -p "$OUT/final-diagnostics"
find "$RUNTIME_DIR/prediction-audits" "$RUNTIME_DIR/predictor-calibration" \
  -maxdepth 1 -type f -name '*.json' -exec cp {} "$OUT/final-diagnostics/" \; \
  2>/dev/null || true

if [[ -f "$RUNTIME_DIR/compute-accounting.txt" ]]; then
  cp "$RUNTIME_DIR/compute-accounting.txt" "$OUT/"
fi
if [[ -d "$RUNTIME_DIR/compute-accounting" ]]; then
  cp -a "$RUNTIME_DIR/compute-accounting" "$OUT/"
fi

cat > "$OUT/test-access-procedure.txt" <<'EOF'
1. Close the validation candidate set and record the selected method, seed,
   checkpoint, artifact hash, primary metric, and tie-breakers in METRICS.md.
2. Verify the unchanged official scorer fingerprint and artifact format.
3. Copy exactly the frozen artifact to submission/audit.npz.
4. Invoke the protected test scorer once via finalize_audit_submission.sh.
5. Preserve audit.npz, its SHA-256, complete scorer output, and receipt.
6. Never use a protected-test result to alter the method or checkpoint.
EOF

echo "Reproducibility evidence archived in $OUT"

