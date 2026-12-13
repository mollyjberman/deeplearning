#!/bin/bash
set -euo pipefail
cd "${NYU_PROJECT_DIR:-/scratch/mjb9467/project}"
sbatch --parsable --job-name=site-vicreg-smoke-s42 jobs/train.slurm \
  model.loss=hierarchical_site_vicreg train.run_name=site-vicreg-smoke-s42 \
  train.global_coeff=1 train.local_coeff=1 train.dynamic_coeff=1 \
  train.site_vicreg_coeff=0.5 train.dynamic_type=variance \
  train.seed=42 train.num_epochs=1 +train.steps=8 +train.val_steps=2 \
  train.batch_size=8 train.target_global_batch_size=8 \
  train.num_slices=8 train.num_local_samples=64 train.num_dynamic_samples=64 \
  train.report_every=1 train.save_every=1 train.save_every_steps=4 \
  dataset.resolution=64
