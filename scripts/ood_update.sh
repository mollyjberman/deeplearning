#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
REMOTE_NAME=${PROJECT_REMOTE_NAME:-work}
REMOTE_URL=${PROJECT_REMOTE_URL:-https://github.com/mollyjberman/active-matter-representation-learning.git}

cd "$PROJECT_DIR"
if ! git remote get-url "$REMOTE_NAME" >/dev/null 2>&1; then
  git remote add "$REMOTE_NAME" "$REMOTE_URL"
fi
git pull --ff-only "$REMOTE_NAME" main
echo "Updated $PROJECT_DIR from $REMOTE_URL"
