#!/bin/bash
# Archive compute evidence for the final report. Run this script on Burst.

set -euo pipefail

RUNTIME_DIR=${1:-/scratch/mjb9467/fall26}
START_TIME=${START_TIME:-2026-12-01}
ACCOUNTING_DIR="$RUNTIME_DIR/compute-accounting"
mkdir -p "$ACCOUNTING_DIR"

# Preserve the assignment-requested receipt verbatim.
sacct -X \
  --starttime="$START_TIME" \
  --user=mjb9467 \
  --format=JobID,JobName%45,Partition,State,Elapsed,AllocTRES%40 \
  > "$RUNTIME_DIR/compute-accounting.txt"

# A machine-readable companion includes restarts and elapsed seconds. Job names
# distinguish GPU training/extraction from CPU extraction and scoring.
sacct -X --noheader --parsable2 \
  --starttime="$START_TIME" \
  --user=mjb9467 \
  --format=JobIDRaw,JobName,Partition,State,Elapsed,ElapsedRaw,Restarts,AllocTRES \
  > "$ACCOUNTING_DIR/jobs.tsv"

{
  echo -e "field\tvalue"
  echo -e "generated_utc\t$(date -u --iso-8601=seconds)"
  echo -e "account\tds_ga_1008_002-2026fa"
  echo -e "gpu_partition\tc12m85-a100-1"
  echo -e "gpu_model\tNVIDIA A100-SXM4-40GB"
  echo -e "gpu_per_reported_job\t1"
  echo -e "cpu_extraction_partition\tn2c48m24"
  echo -e "amp\tdisabled"
  echo -e "short_budget_updates\t160"
  echo -e "confirmation_budget_updates\t5000"
  echo -e "short_seed\t42"
  echo -e "confirmation_seeds\t42,43,44"
} > "$ACCOUNTING_DIR/context.tsv"

# Preserve every manifest because it binds method, seed, budget, commit, and
# job IDs. Missing optional manifests are expected.
find "$RUNTIME_DIR" -maxdepth 1 -type f -name '*jobs.tsv' -print0 \
  | sort -z \
  | while IFS= read -r -d '' manifest; do
      name=$(basename "$manifest")
      cp "$manifest" "$ACCOUNTING_DIR/$name"
    done

# Training writes peak allocated GPU memory into metrics.jsonl. Older runs may
# lack it; leave them absent rather than estimating a value.
{
  echo -e "run\tpeak_gpu_allocated_gib\tsource"
  find "$RUNTIME_DIR/checkpoints" -mindepth 2 -maxdepth 2 \
    -type f -name metrics.jsonl -print0 2>/dev/null \
    | sort -z \
    | while IFS= read -r -d '' metrics; do
        peak=$(jq -r \
          'select(."system/cuda_peak_memory_allocated_gib" != null) |
           ."system/cuda_peak_memory_allocated_gib"' "$metrics" \
          | sort -n | tail -1)
        if [[ -n "$peak" ]]; then
          printf '%s\t%s\t%s\n' \
            "$(basename "$(dirname "$metrics")")" "$peak" "$metrics"
        fi
      done
} > "$ACCOUNTING_DIR/peak-gpu-memory.tsv"

# Final process-level peak lines are a second source for completed recent runs.
grep -H 'peak CUDA memory:' "$RUNTIME_DIR"/logs/*.out 2>/dev/null \
  > "$ACCOUNTING_DIR/peak-gpu-memory-log-lines.txt" || true

# Record scheduler failures/requeues without treating warning-only stderr as a
# failed scientific run.
awk -F'|' 'BEGIN {OFS="\t"; print "job_id","job_name","state","restarts","elapsed"}
  $4 !~ /^COMPLETED/ || ($7 + 0) > 0 {print $1,$2,$4,$7,$5}' \
  "$ACCOUNTING_DIR/jobs.tsv" > "$ACCOUNTING_DIR/restarts-and-failures.tsv"

echo "Compute accounting archived in $ACCOUNTING_DIR"
echo "Assignment receipt: $RUNTIME_DIR/compute-accounting.txt"
