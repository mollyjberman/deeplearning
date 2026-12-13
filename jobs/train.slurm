#!/bin/bash
#SBATCH --job-name=active-matter-jepa
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/mjb9467/fall26/logs/%x-%j.out
#SBATCH --error=/scratch/mjb9467/fall26/logs/%x-%j.err
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

set -euo pipefail

PROJECT_DIR=/scratch/mjb9467/project
RUNTIME_DIR=/scratch/mjb9467/fall26

mkdir -p "$RUNTIME_DIR/logs" "$RUNTIME_DIR/checkpoints" \
  "$RUNTIME_DIR/dataset_cache" "$RUNTIME_DIR/pip-cache"

source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

export PIP_CACHE_DIR="$RUNTIME_DIR/pip-cache"
export PYTHONUNBUFFERED=1
# Batch training must not depend on an interactive third-party login. Callers
# can opt into online tracking with `WANDB_MODE=online sbatch ...` after
# configuring a key; checkpoints and Slurm logs remain the source of truth.
export WANDB_MODE=${WANDB_MODE:-disabled}
# Some Burst compute-node srun environments omit USER even though the batch
# shell has an account identity. OmegaConf resolves scratch paths from USER.
export USER=${USER:-$(id -un)}

cd "$PROJECT_DIR"

if [[ -n "${EXPECTED_GIT_COMMIT:-}" && "$(git rev-parse HEAD)" != "$EXPECTED_GIT_COMMIT" ]]; then
  echo "Git commit changed after submission; refusing mixed-code training." >&2
  exit 3
fi

RUN_DIR=${TRAIN_RUN_DIR:-$RUNTIME_DIR/checkpoints/${SLURM_JOB_NAME}-${SLURM_JOB_ID}}
RESUME_FROM=${TRAIN_RESUME_FROM:-auto}

echo "Start: $(date --iso-8601=seconds)"
echo "Job ID: ${SLURM_JOB_ID:-interactive}"
echo "Host: $(hostname)"
echo "Project: $PROJECT_DIR"
echo "Dataset: $THE_WELL_DATA_DIR/active_matter"
echo "Run directory: $RUN_DIR"
echo "Checkpoint resume source: $RESUME_FROM"
echo "Git commit: $(git rev-parse HEAD)"
echo "Git status:"
git status --short
python --version
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA build:", torch.version.cuda); print("CUDA available:", torch.cuda.is_available())'
nvidia-smi

PYTHON_BIN=$(command -v python)
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "Conda Python executable was not found after environment activation" >&2
  exit 2
fi
echo "Python executable: $PYTHON_BIN"
echo "Runtime user: $USER"
echo "W&B mode: $WANDB_MODE"

TRAIN_PID=""
REQUEUE_REQUESTED=0
SELF_TRIGGER_PID=""
SELF_TRIGGER_ARMED=0
SELF_TRIGGER_MARKER=""

handle_preemption() {
  if [[ "$REQUEUE_REQUESTED" -eq 1 ]]; then
    return
  fi
  REQUEUE_REQUESTED=1
  echo "Preemption signal received at $(date --iso-8601=seconds)"
  if [[ -n "$TRAIN_PID" ]]; then
    scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null \
      || kill -USR1 "$TRAIN_PID" 2>/dev/null \
      || true
    wait "$TRAIN_PID" || true
  fi
  echo "Requesting requeue for job $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}

trap handle_preemption USR1 TERM

srun --unbuffered --gres=gpu:1 --export=ALL,USER="$USER" \
  "$PYTHON_BIN" -m physics_jepa.train_jepa \
  configs/train_activematter_fall26.yaml \
  "train.run_dir=$RUN_DIR" \
  "train.resume_from=$RESUME_FROM" \
  "$@" &
TRAIN_PID=$!

# The requeue smoke test can exercise the real checkpoint/restart path without
# relying on a login-node watcher. On the first execution only, wait until the
# trainer has produced a full checkpoint and then signal the training step.
# After the trainer checkpoint-exits, this batch shell explicitly requests the
# requeue. The marker persists so the restarted execution cannot trigger twice.
if [[ "${REQUEUE_SMOKE_SELF_TRIGGER:-0}" == "1" ]]; then
  mkdir -p "$RUN_DIR"
  SELF_TRIGGER_MARKER="$RUN_DIR/.self-requeue-triggered"
  if [[ ! -e "$SELF_TRIGGER_MARKER" ]]; then
    SELF_TRIGGER_ARMED=1
    (
      while kill -0 "$TRAIN_PID" 2>/dev/null; do
        checkpoint=$(find "$RUN_DIR" -maxdepth 1 -type f \
          -name 'checkpoint-*.pt' -print -quit 2>/dev/null || true)
        if [[ -n "$checkpoint" ]]; then
          echo "Self-triggering requeue after checkpoint: $checkpoint"
          scancel --signal=USR1 "${SLURM_JOB_ID}.0"
          : > "$SELF_TRIGGER_MARKER"
          exit 0
        fi
        sleep 5
      done
    ) &
    SELF_TRIGGER_PID=$!
  else
    echo "Self-trigger marker found; this is the resumed execution"
  fi
fi

TRAIN_STATUS=0
wait "$TRAIN_PID" || TRAIN_STATUS=$?

if [[ "$SELF_TRIGGER_ARMED" -eq 1 && -e "$SELF_TRIGGER_MARKER" ]]; then
  echo "Self-triggered training step exited with status $TRAIN_STATUS"
  echo "Requesting requeue for job $SLURM_JOB_ID"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi

if [[ "$TRAIN_STATUS" -ne 0 ]]; then
  exit "$TRAIN_STATUS"
fi
echo "End: $(date --iso-8601=seconds)"
