#!/usr/bin/env bash

set -euo pipefail

EXPECTED_SHA256="da90da7af1105309292f34177423630ad01d34e120fd59ace12d6ba3f281f00c"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCORER="$PROJECT_DIR/score.py"

if [[ ! -f "$SCORER" ]]; then
  echo "Official scorer not found: $SCORER" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(sha256sum "$SCORER" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(shasum -a 256 "$SCORER" | awk '{print $1}')"
else
  echo "Neither sha256sum nor shasum is available to verify score.py." >&2
  exit 1
fi

if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "Official scorer hash mismatch." >&2
  echo "Expected: $EXPECTED_SHA256" >&2
  echo "Actual:   $ACTUAL_SHA256" >&2
  exit 1
fi

echo "Official scorer verified: $ACTUAL_SHA256"
