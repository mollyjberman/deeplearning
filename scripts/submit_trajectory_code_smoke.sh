#!/bin/bash
set -euo pipefail

cd "${NYU_PROJECT_DIR:-/scratch/mjb9467/project}"
sbatch --parsable --job-name=trajectory-code-smoke-s42 jobs/train.slurm \
  model.loss=trajectory_code_correct \
  train.run_name=trajectory-code-smoke-s42 \
  train.trajectory_group_size=2 \
  train.trajectory_code_dim=32 \
  train.bcs_coeff=1 \
  train.std_coeff=1 \
  train.cov_coeff=1 \
  train.seed=42 \
  train.num_epochs=1 \
  +train.steps=8 \
  +train.val_steps=2 \
  train.batch_size=8 \
  train.target_global_batch_size=8 \
  train.report_every=1 \
  train.save_every=1 \
  train.save_every_steps=4 \
  dataset.resolution=64
