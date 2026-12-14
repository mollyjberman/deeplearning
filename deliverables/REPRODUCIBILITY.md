# Reproducibility record

The exact current loss and gradient paths are documented in
[METHOD_DEFINITION.md](METHOD_DEFINITION.md).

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
- Short-run workflows never request test scores. The final guarded workflow
  requested test exactly once after validation selection was frozen.

## Recorded training jobs

| Method | Job IDs | Seeds | Updates | Resolution |
|---|---|---|---:|---:|
| Prediction-only pilot | 73536 | 42 | 160 | 224 |
| VICReg pilot | 73463 | 42 | 160 | 224 |
| Legacy SIGReg pilot | 73464 | 42 | 160 | 224 |
| Corrected SIGReg pilot | 73537 | 42 | 160 | 224 |
| Hierarchical SIGReg pilot | 73466 | 42 | 160 | 224 |
| Hierarchical confirmation | 74800, 74801, 74802 | 42, 43, 44 | 5,000 | 224 |
| VICReg confirmation | 74803, 74804, 74805 | 42, 43, 44 | 5,000 | 224 |
| Site-VICReg confirmation | 75365, 75367, 75369 | 42, 43, 44 | 5,000 | 224 |

Checkpoint hashes are machine-generated from the final scratch contents by
`archive_reproducibility.sh`; they are not duplicated manually in this tracked
document. The frozen seed-44 Site-VICReg checkpoint is the final source:
`confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt`.

## Artifact record

Validation artifacts remain under `/scratch/mjb9467/fall26/artifacts` and
`/scratch/mjb9467/fall26/validation-artifacts`. Their hashes and scorer outputs
are generated into `/scratch/mjb9467/fall26/reproducibility/` after the final
queued jobs finish. The tracked numerical source of truth is `METRICS.md`; raw
NPZ files and repeated hash ledgers are intentionally not committed.

## Final artifact and protected scorer

- Frozen artifact: `/scratch/mjb9467/fall26/submission/audit.npz`
- Artifact SHA-256: `02ec3b30b96488f28d9509367879225961b493340bb4c0f1e62bf8a068b02d93`
- Official scorer SHA-256: `da90da7af1105309292f34177423630ad01d34e120fd59ace12d6ba3f281f00c`
- Test result: linear mean MSE `0.2422`; kNN mean MSE `0.2990`

The scorer was invoked once after freeze. The verbatim receipt, component
scores, shapes, and interpretation boundary are in `FINAL_TEST_RECEIPT.md`.

## Post-hoc trajectory sensitivity evidence

- Completed job: `77081` (`COMPLETED`, exit `0:0`, elapsed `00:00:30`).
- Inputs: nine frozen validation artifacts, three methods by seeds 42--44.
- Grouping: `file_id:object_id`, 24 validation trajectory clusters.
- Resampling: 10,000 paired bootstrap draws, seed `20261213`.
- Outputs:
  `/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity.{json,md}`.
- Hash ledger:
  `/scratch/mjb9467/fall26/posthoc/trajectory-grouped-sensitivity-sha256.txt`.
- Verification: both output hashes returned `OK`.

The analysis is validation-only and post-freeze. It did not reopen test or
change the selected artifact.

## Post-hoc sampled-site-only evidence

- Training jobs: `77152`, `77154`, `77156` for seeds 42--44.
- Extraction jobs: `77153`, `77155`, `77157`.
- Validation scoring job: `77158`; diagnostics job: `77159`.
- Training commit: `2a8df200b43b465bd185237f58f22d8ecc9b063b`.
- Budget: 5,000 updates, 100-update warmup, batch size 8, resolution 224.
- Objective: prediction coefficient 2 plus sampled-site VICReg coefficient 1,
  with 256 sites and inner variance/covariance weights 40/2.
- Disabled components: global, local, and dynamic coefficients are zero.
- Artifacts:
  `/scratch/mjb9467/fall26/validation-artifacts/posthoc-site-only-s{42,43,44}.npz`.
- Scores:
  `/scratch/mjb9467/fall26/posthoc-site-only-validation-scores.txt`.
- Diagnostics:
  `/scratch/mjb9467/fall26/diagnostics/posthoc-site-only-s{42,43,44}-val.json`.

All eight dependent jobs completed with exit code `0:0`. The artifacts contain
train and validation only. This experiment was run after selection and test
freeze and cannot change `audit.npz` or its receipt.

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

After the final validation jobs finish, archive the evidence with:

```bash
cd /scratch/mjb9467/project
source /scratch/mjb9467/miniforge3/etc/profile.d/conda.sh
conda activate project
source /scratch/mjb9467/env.sh
bash scripts/archive_compute_accounting.sh
bash scripts/archive_reproducibility.sh
```

The second command preserves manifests, current Git identity/history, source
and official-scorer fingerprints, checkpoint and artifact hashes, the Conda
environment, `pip freeze`, a Slurm-log index, compute accounting, and the
single-use final test procedure under
`/scratch/mjb9467/fall26/reproducibility/`. It does not invoke the test scorer.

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
