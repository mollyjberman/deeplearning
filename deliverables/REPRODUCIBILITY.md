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
- Peak GPU memory: recorded per run from
  `system/cuda_peak_memory_allocated_gib` in `metrics.jsonl` when available;
  older runs without this field are explicitly left missing.
- Total allocated GPU hours: derived from the archived `sacct` receipt after
  the candidate set closes; do not confuse elapsed provisioning time with
  successful training time.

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

Run the following on Burst after the final queued jobs finish:

```bash
cd /scratch/mjb9467/project
bash scripts/archive_compute_accounting.sh
```

This writes the assignment-requested historical ledger to
`/scratch/mjb9467/fall26/compute-accounting.txt` and an expanded archive under
`/scratch/mjb9467/fall26/compute-accounting/`. The expanded archive contains:

- `jobs.tsv`: job ID, name, partition, state, wall time, elapsed seconds,
  restart count, and allocated TRES;
- `context.tsv`: A100 40 GB hardware, partitions, seeds, update budgets, and
  AMP status;
- copied experiment manifests binding job IDs to seeds, commits, and budgets;
- `peak-gpu-memory.tsv` and raw peak-memory log lines where available; and
- `restarts-and-failures.tsv`, preserving provisioning and retry history.

GPU training and GPU extraction use `c12m85-a100-1` with one A100 40 GB. CPU
fallback extraction uses `n2c48m24`; its elapsed time is retained separately in
the job ledger. The 160-update screens use seed 42. Confirmations use seeds 42,
43, and 44 at 5,000 updates. Missing peak-memory records from older runs must be
reported as unavailable, not reconstructed from allocation limits.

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
