# Project status and assignment compliance

## Project

This project trains a JEPA from scratch on the official `active_matter` data.
Alpha and zeta are never used during representation training. After training,
the encoder is frozen and the unchanged course `score.py` evaluates whether its
embeddings expose alpha and zeta to linear and kNN regression.

The proposed hierarchical anti-collapse loss combines global regularization
over pooled embeddings, local regularization over sampled latent sites, and
dynamic regularization over context-to-target latent changes.

## Verified work

Five matched 160-update, seed-42 experiments completed with the same encoder,
predictor, resolution, pooling, and validation scorer:

| Method | Linear mean MSE | kNN mean MSE |
|---|---:|---:|
| Prediction only | 0.3317 | 0.4559 |
| VICReg | 0.3063 | **0.3314** |
| Legacy SIGReg | 0.3091 | 0.4591 |
| Corrected SIGReg | 0.3207 | 0.4620 |
| Hierarchical SIGReg | **0.2283** | 0.5063 |

Hierarchical improves linear mean MSE by 25.5% relative to VICReg, but VICReg
has better kNN performance and healthier pooled geometry:

| Method | RankMe | Participation ratio | Mean std |
|---|---:|---:|---:|
| VICReg | **11.491** | **3.194** | **0.15157** |
| Hierarchical SIGReg | 4.920 | 1.032 | 0.06920 |

The main finding is that hierarchical regularization makes the physical
parameters more linearly accessible, while VICReg better preserves global
geometry. Probe performance and non-collapse are not equivalent.

Additional pilots tested slow-fast channels, flow alignment, difference-field
innovation, and geometry ablations. They indicate that the dynamic term causes
most of the hierarchical linear-probe improvement. Local-only and local-plus-
dynamic runs were not completed and are not treated as negative results.

## Current confirmation

Hierarchical SIGReg and VICReg are being confirmed at seeds 42, 43, and 44 for
5,000 updates.

The initial launcher used one epoch, but one epoch contains only 1,618 batches.
Those updates and checkpoints are valid. The tested repair resumes them, permits
four epochs, and stops at exactly 5,000 global updates. The dataset, model,
losses, and evaluation logic were not changed. No held-out test score has been
requested.

## Assignment compliance

| Requirement | Status |
|---|---|
| Official data/fixed splits; random initialization | Satisfied |
| No alpha/zeta in representation training | Satisfied |
| JEPA with fewer than 100M parameters | 2,857,968 parameters |
| Prediction-only, VICReg, and SIGReg baselines | Completed |
| Frozen-encoder linear and kNN evaluation | Completed on validation |
| Unchanged official `score.py` | Satisfied |
| Separate collapse diagnostics | Completed |
| Validation-only selection; test reserved until freeze | Satisfied |
| Checkpoints, requeue, configs, logs, and environment | Implemented |
| Final `audit.npz`, test receipt, and video | Pending confirmation |

## Remaining steps

1. Finish and score the six 5,000-update confirmation runs.
2. Select and freeze the best validation checkpoint.
3. Create and validate `audit.npz`.
4. Run `python score.py --test audit.npz` once and save its receipt.
5. Insert final metrics into the video/report and submit the required package.

Detailed evidence is in `METRICS.md`, `REPRODUCIBILITY.md`,
`RESEARCH_VARIANTS.md`, and `/scratch/mjb9467/fall26`.
