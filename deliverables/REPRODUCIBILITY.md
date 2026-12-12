# Reproducibility record

## Source

- Repository remote: `git@github.com:mollyjberman/deeplearning.git`
- Branch: `feature/hierarchical-anticollapse`
- Training commit: record the exact commit from each Slurm log/checkpoint;
  replacement jobs were submitted after the original matrix manifest.
- Evaluation automation and repairs: preserved in Git history and extraction
  logs rather than represented by one misleading global commit.

## Compute

- Access: NYU HPC Cloud Bursting through Open OnDemand.
- Account: `ds_ga_1008_002-2026fa`.
- GPU partition: `c12m85-a100-1`.
- GPU: one NVIDIA A100 40 GB per training or extraction job.
- CPU scoring partition: `n2c48m24`.
- Runtime storage: `/scratch/mjb9467/fall26`.
- Automatic mixed precision: disabled in the reported training path.
- Model parameters: 2,056,304 encoder + 801,664 predictor = 2,857,968 total.
- Peak GPU memory: TBD from final selected run.
- Total allocated GPU hours: TBD from final `sacct` accounting.

## Data and label isolation

- Dataset: The Well `active_matter` with the supplied official splits.
- Representation training uses `train.include_labels=false`.
- Alpha and zeta are stored with exported frozen embeddings only for the
  unchanged downstream scorer.
- No test score is requested by the short-run evaluation workflow.

## Training jobs

| Method | Job ID | Seed | Updates | Resolution | Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---|
| Prediction-only | 73536 | 42 | 160 | 224 | TBD |
| VICReg | 73463 | 42 | 160 | 224 | TBD |
| Legacy SIGReg | 73464 | 42 | 160 | 224 | TBD |
| Corrected SIGReg | 73537 | 42 | 160 | 224 | TBD |
| Hierarchical SIGReg | 73466 | 42 | 160 | 224 | TBD |

## Artifact record

| Method | Artifact | SHA-256 | Scorer receipt |
|---|---|---|---|
| Prediction-only | `short-prediction-only-s42.npz` | TBD | TBD |
| VICReg | `short-vicreg-s42.npz` | TBD | TBD |
| Legacy SIGReg | `short-legacy-sigreg-s42.npz` | TBD | TBD |
| Corrected SIGReg | `short-corrected-sigreg-s42.npz` | TBD | TBD |
| Hierarchical SIGReg | `short-hierarchical-s42.npz` | TBD | TBD |

## Compute accounting fields

For every reported run, archive job ID, GPU type/count, elapsed time, restart
count, maximum resident memory, peak GPU memory when available, update count,
resolution, seed, AMP status, and source commit. Report both useful training
time and provisioning/requeue overhead rather than conflating the two.

## Environment

Follow `ENV.md` to archive Python, PyTorch, CUDA, installed requirements, GPU
model, resolved Hydra configuration, and the relevant Slurm stdout/stderr.

## Statement of contributions

Molly Berman independently designed the project direction, made experimental
decisions, ran and monitored the NYU Burst experiments, interpreted the
results, and is responsible for every claim in the submission.

## Use of LLM tools

OpenAI Codex was used as an assistive tool for code review, debugging,
test-writing, experiment orchestration, documentation drafting, and analysis
organization. Molly Berman reviewed the generated changes, executed the
experiments, verified numerical claims against saved outputs, and retains
responsibility for the final methods, references, and conclusions. No LLM
output or synthetic data was used as representation-training data.
