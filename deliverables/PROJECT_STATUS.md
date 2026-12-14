# Project status and assignment compliance

## Project

This project trains a JEPA from scratch on the official `active_matter` data.
Alpha and zeta are never used during representation training. After training,
the encoder is frozen and the unchanged course `score.py` evaluates whether its
embeddings expose alpha and zeta to linear and kNN regression.

The final proposed Site-VICReg loss combines global regularization over pooled
embeddings, local regularization over sampled latent sites, dynamic
regularization over context-to-target latent changes, and site-level
variance/covariance control.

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
innovation, and geometry ablations. The completed factorial matrix indicates
that the dynamic term causes most of the hierarchical linear-probe improvement;
local-only contributes little, while local-plus-dynamic nearly recovers the
full hierarchical linear result.

## Confirmation result

Hierarchical SIGReg, VICReg, and Site-VICReg completed at seeds 42, 43, and 44
for exactly 5,000 updates. Site-VICReg achieves validation linear mean MSE
`0.2328 +/- 0.0195` and kNN mean MSE `0.2507 +/- 0.0234`, compared with
VICReg's `0.3706 +/- 0.0072` and `0.3864 +/- 0.0192`. Hierarchical remains
competitive on the linear probe (`0.2354 +/- 0.0196`) but has substantially
worse kNN MSE (`0.5011 +/- 0.0200`).

The initial launcher used one epoch, but one epoch contains only 1,618 batches.
Those updates and checkpoints were valid. The tested repair resumed them,
permitted four epochs, and stopped at exactly 5,000 global updates. The dataset,
model, losses, and evaluation logic were not changed. Hierarchical seed 43 was
initially frozen before test access, but that selection was withdrawn while the
submission directory was still empty. Validation has been transparently
reopened for a preregistered Site-VICReg matrix. That matrix and the three-seed
confirmation and final clean-prediction audits are complete. Site-VICReg seed
44 is frozen under the fixed selection rule (linear `0.2206`, kNN `0.2259`).
Predictor-only calibration reduced clean normalized prediction MSE by about 56%
while preserving the encoder bit-for-bit, showing that the original predictor
was under-calibrated. Calibration does not change the submitted representation.
Validation is closed. The one-time held-out test produced linear mean MSE
`0.2422` and kNN mean MSE `0.2990`; it did not alter the selection.

The post-freeze trajectory-grouped sensitivity check also completed. It
equal-weighted 24 validation trajectories and used 10,000 paired bootstrap
draws. Site-VICReg retains clear mean-MSE advantages over VICReg for linear
(`0.1378 [0.1008, 0.1777]`) and kNN (`0.1357 [0.0710, 0.2149]`) probes. It is
unresolved from hierarchical SIGReg for linear probes (`0.0026
[-0.0244, 0.0308]`) and clearly better for kNN (`0.2504
[0.1568, 0.3538]`). This post-hoc result does not change the frozen model.

A second post-freeze ablation trained prediction plus sampled-site VICReg with
the global, local, and dynamic coefficients set to zero for 5,000 updates at
seeds 42--44. It obtains linear MSE `0.2242 +/- 0.0296` and kNN MSE
`0.2542 +/- 0.0283`, effectively matching the full objective's `0.2328 +/-
0.0195` and `0.2507 +/- 0.0234`. The full objective remains much broader and
better conditioned (RankMe `47.258` versus `19.746`; condition `174` versus
`692`). The defensible mechanism claim is therefore that sampled-site VICReg
is sufficient for the probe gain, while the hierarchy improves spectral
geometry. This analysis cannot change the frozen artifact or receipt.

## Assignment compliance

| Requirement | Status |
|---|---|
| Official data/fixed splits; random initialization | Satisfied |
| No alpha/zeta in representation training | Satisfied |
| JEPA with fewer than 100M parameters | 2,857,968 parameters |
| Prediction-only, VICReg, and SIGReg baselines | Completed |
| Frozen-encoder linear and kNN evaluation | Completed on validation and once on final test |
| Unchanged official `score.py` | Satisfied |
| Separate collapse diagnostics | Completed |
| Validation-only selection; test reserved until freeze | Satisfied |
| Checkpoints, requeue, configs, logs, and environment | Implemented |
| Final `audit.npz` and test receipt | Completed and hash-verified |
| Equal-trajectory validation sensitivity | Completed and hash-verified |
| Four-minute video | Pending export/upload |

## Remaining steps

1. Export and verify the four-minute video with the final receipt included.
2. Upload the video, `audit.npz`, and the verbatim receipt to Brightspace.
3. Preserve the downloaded hashes and cluster evidence without rescoring test.

Detailed evidence is in `METRICS.md`, `REPRODUCIBILITY.md`,
`ARCHITECTURE_EXPERIMENTS.md`, and `/scratch/mjb9467/fall26`. The superseded
research-variant plan is retained under `docs/archive/`.
