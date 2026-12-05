#!/bin/bash
set -euo pipefail

PROJECT_DIR=${NYU_PROJECT_DIR:-/scratch/mjb9467/project}
REMOTE_NAME=${PROJECT_REMOTE_NAME:-work}
REMOTE_URL=${PROJECT_REMOTE_URL:-https://github.com/mollyjberman/deeplearning.git}
PROJECT_BRANCH=${PROJECT_BRANCH:-feature/hierarchical-anticollapse}

cd "$PROJECT_DIR"
if ! git remote get-url "$REMOTE_NAME" >/dev/null 2>&1; then
  git remote add "$REMOTE_NAME" "$REMOTE_URL"
fi
git fetch "$REMOTE_NAME" "$PROJECT_BRANCH"
if git show-ref --verify --quiet "refs/heads/$PROJECT_BRANCH"; then
  git switch "$PROJECT_BRANCH"
else
  git switch --track -c "$PROJECT_BRANCH" "$REMOTE_NAME/$PROJECT_BRANCH"
fi
git pull --ff-only "$REMOTE_NAME" "$PROJECT_BRANCH"
echo "Updated $PROJECT_DIR from $REMOTE_URL branch $PROJECT_BRANCH"
