# Local development and NYU Burst training

Edit and review the project locally. GitHub carries source changes to NYU
Burst; the large dataset and generated artifacts stay on NYU.

## Local preflight before NYU

The trainer's `device: auto` policy selects CUDA, then Apple MPS, then CPU.
Before submitting a Slurm job, run the dataset-free end-to-end check locally:

```bash
python scripts/local_preflight.py --device auto --steps 2
```

This exercises the real convolutional encoder and predictor, hierarchical
anti-collapse loss, backward pass, optimizer and scheduler, atomic checkpoint
save/restore, and scorer-compatible embedding export. It intentionally uses
synthetic tensors, so it validates the software path but not The Well data
loading, A100 behavior, throughput, or scientific results. Keep full smoke and
production experiments on NYU Burst.

## Locations

- Local source: `/Users/molly/practice/deeplearning/project`
- GitHub: `mollyjberman/deeplearning` (private)
- Operational branch: `feature/hierarchical-anticollapse`
- NYU source: `/scratch/mjb9467/project`
- NYU dataset: `$THE_WELL_DATA_DIR/active_matter`
- NYU Conda environment: `/scratch/mjb9467/miniforge3/envs/project`
- NYU outputs: `/scratch/mjb9467/fall26`

## Local workflow

Changes made locally are committed and pushed to the GitHub remote named
`work`. Dataset files, logs, caches, embeddings, and checkpoints are ignored.

```bash
git status
git add PATHS_TO_COMMIT
git commit -m "Describe the change"
git push work feature/hierarchical-anticollapse
```

## NYU Open OnDemand workflow

NYU does not currently expose this class's Burst login node through normal SSH;
the documented `ssh burst` route returns `No route to host`. Open an OOD
terminal or Code Server session and run:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

./scripts/ood_update.sh
./scripts/training_status.sh
```

The first private-repository pull may request GitHub authentication. Authenticate
once in the OOD session and allow Git's credential helper to remember it if the
environment offers that option.

`jobs/train.slurm` requests one A100, activates the existing environment, reads
the existing dataset, and writes outputs beneath `/scratch/mjb9467/fall26`.
The bare training defaults are VICReg and are useful only as an example. The
confirmed Site-VICReg recipe is submitted by
`scripts/submit_site_vicreg_confirmation.sh`; it refuses to overwrite an
existing confirmation manifest.

## Checkpoint and requeue behavior

Production training writes versioned full-state checkpoints atomically beneath
`/scratch/$USER/fall26/checkpoints`. A checkpoint includes model and loss-module
state, optimizer and scheduler state, epoch/batch/global-step counters, resolved
configuration, source/job metadata, and Python/NumPy/PyTorch/CUDA RNG states.

`jobs/train.slurm` requests a warning signal 120 seconds before termination. It
forwards that signal to training, waits for a checkpoint at the next optimizer
boundary, and then asks Slurm to requeue the same job. The requeued job reuses
the same run directory and selects the newest readable checkpoint, ignoring
partial or corrupt files.

To resume a stopped run manually:

```bash
TRAIN_RUN_DIR=/scratch/$USER/fall26/checkpoints/RUN-NAME \
  scripts/submit_train.sh model.loss=hierarchical_sigreg
```

Before production experiments, perform one short Burst smoke run, send it a
USR1 signal with `scontrol`, and confirm that the log reports the same run
directory, a non-null resume source, and an increasing global step.

## Step 8 smoke matrix

The tracked smoke subset contains 64 deterministic indices and is for pipeline
debugging only. It must never be reported as a scientific result. Submit the
five required objective checks with:

```bash
cd /scratch/mjb9467/project
./scripts/ood_update.sh
./scripts/submit_smoke_matrix.sh
./scripts/training_status.sh
```

After all five jobs finish, validate their full-state checkpoints:

```bash
python scripts/verify_smoke_runs.py \
  --manifest /scratch/mjb9467/fall26/smoke-jobs.tsv \
  --output /scratch/mjb9467/fall26/smoke-verification.json
```

The verifier requires eight completed steps, finite model/loss state, the exact
submitted Git commit, the expected objective name, and disabled pretraining
labels. Passing this smoke matrix authorizes embedding-export testing; it does
not authorize scientific conclusions.

Test the actual Slurm requeue path separately:

```bash
job_output=$(./scripts/submit_requeue_smoke.sh)
echo "$job_output"
# After squeue reports RUNNING, use the printed job ID:
./scripts/trigger_requeue_smoke.sh JOB_ID
```

The same Slurm job should return to the queue and its next log segment should
report a non-null checkpoint resume source with an increasing global step.

Do not run training on a login node or in a zero-GPU Jupyter session.

## Step 10 deterministic embedding extraction

After a checkpoint has been selected using validation-only criteria, request a
GPU session or submit an extraction job and run:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh

python scripts/extract_embeddings.py \
  --checkpoint /scratch/mjb9467/fall26/checkpoints/RUN/checkpoint-N.pt \
  --config configs/train_activematter_fall26.yaml \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output /scratch/mjb9467/fall26/validation-artifacts/METHOD-SEED.npz \
  --batch-size 16 \
  --num-workers 4 \
  --device cuda \
  --splits train val
```

Extraction always uses the context window, zero augmentation noise, stride-one
enumeration, deterministic dataset order, and global mean pooling over all
latent site axes. It stores raw labels only beside the frozen embeddings for
the official downstream scorer; labels never enter the encoder. The command
refuses architecture/config mismatches, duplicate IDs, non-finite values,
dimensions above 1024, and non-Unicode IDs, then atomically writes the NPZ.

Validate with the train/validation-only wrapper, which reproduces the official
probe protocol without opening the test split:

```bash
python scripts/score_validation_only.py \
  /scratch/mjb9467/fall26/validation-artifacts/METHOD-SEED.npz \
  --data "$THE_WELL_DATA_DIR/active_matter"
```

The selected seed-44 artifact has already received its one protected-test
evaluation. Do not pass `--test`, rerun the finalization script, or score a new
artifact on test. Use the saved receipt in
`deliverables/FINAL_TEST_RECEIPT.md`.
