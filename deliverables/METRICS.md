# Final project metrics

## Current evidence summary

The frozen submission method is **Site-VICReg seed 44**. At 5,000 updates over
three seeds, Site-VICReg improves both validation probes and global embedding
geometry. Clean prediction audits show that it remains predictive but is less
aligned than VICReg and hierarchical SIGReg. Predictor-only calibration
recovers much of that gap without changing the encoder. This supports a joint-
optimization explanation rather than complete loss of predictable information,
but does not establish that explanation causally.

The completed post-hoc trajectory sensitivity analysis gives all 24 validation
trajectories equal weight. It preserves the Site-VICReg advantage over VICReg
for both probes, finds no resolved linear difference from hierarchical SIGReg,
and preserves a large Site-VICReg kNN advantage over hierarchical SIGReg.

A later matched, post-freeze causal ablation removes the global, local, and
dynamic terms while retaining prediction plus sampled-site VICReg. This
site-only comparator matches the full objective on both probes but has much
worse spectral geometry. The sampled-site term therefore appears sufficient
for the downstream probe gain, while the additional hierarchy is supported as
a geometry-improving component rather than a demonstrated probe improvement.

### Final protected-test result

After validation closed and seed 44 was frozen, the official scorer was run
once on `audit.npz`: linear alpha `0.0688`, linear zeta `0.4157`, linear mean
`0.2422`; kNN alpha `0.1136`, kNN zeta `0.4845`, kNN mean `0.2990`. This is
held-out evidence for the selected representation. Baselines were not scored
on test, so all method-versus-baseline claims below remain validation-only.
The exact receipt and hashes are in `FINAL_TEST_RECEIPT.md`.

### Matched 5,000-update comparison (mean +/- sample SD)

| Method | Linear alpha | Linear zeta | Linear mean | kNN alpha | kNN zeta | kNN mean | Raw noisy prediction MSE | RankMe | Condition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hierarchical | 0.0670 +/- 0.0097 | 0.4038 +/- 0.0383 | 0.2354 +/- 0.0196 | 0.2170 +/- 0.0347 | 0.7853 +/- 0.0083 | 0.5011 +/- 0.0200 | **0.0225 +/- 0.0026** | 2.861 +/- 0.115 | 30,656 +/- 2,090 |
| VICReg | 0.2027 +/- 0.0300 | 0.5385 +/- 0.0217 | 0.3706 +/- 0.0072 | 0.2942 +/- 0.0703 | 0.4786 +/- 0.0380 | 0.3864 +/- 0.0192 | 0.0922 +/- 0.0118 | 15.372 +/- 1.433 | 854 +/- 128 |
| Site-VICReg | **0.0701 +/- 0.0121** | **0.3955 +/- 0.0336** | **0.2328 +/- 0.0195** | **0.1075 +/- 0.0184** | **0.3939 +/- 0.0284** | **0.2507 +/- 0.0234** | 0.9576 +/- 0.0524 | **47.258 +/- 1.061** | **174 +/- 4** |

Seeds are 42, 43, and 44. Each aggregate is the arithmetic mean of alpha and
zeta MSE. Site-VICReg reduces linear mean MSE by 37.2% relative to VICReg and
kNN mean MSE by 35.1%. Its raw noisy-validation prediction MSE is 10.4x VICReg
and 42.6x hierarchical, but the clean normalized audit below is the appropriate
predictive comparison. No protected-test score was used.

### Post-freeze sampled-site-only causal comparator

This validation-only experiment was run after the artifact and protected-test
receipt were frozen. It uses the same encoder, predictor, augmentation,
batch size, 224 resolution, 256 sampled sites, inner variance/covariance
weights `40/2`, 100-update warmup, 5,000-update budget, and seeds 42--44 as the
full Site-VICReg confirmation. Its objective is only
`2 * prediction MSE + sampled-site VICReg`; global SIGReg, local SIGReg, and
dynamic variance have coefficient zero.

| Seed | Linear alpha | Linear zeta | Linear mean | kNN alpha | kNN zeta | kNN mean |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.0850 | 0.4192 | 0.2521 | 0.1689 | 0.3591 | 0.2640 |
| 43 | 0.0667 | 0.3881 | 0.2274 | 0.1311 | 0.4212 | 0.2762 |
| 44 | 0.0631 | 0.3234 | 0.1932 | 0.1044 | 0.3401 | 0.2223 |
| Mean +/- sample SD | -- | -- | **0.2242 +/- 0.0296** | -- | -- | **0.2542 +/- 0.0283** |

| Objective | Linear mean | kNN mean | Raw noisy prediction MSE | RankMe | Participation | Condition |
|---|---:|---:|---:|---:|---:|---:|
| Full Site-VICReg | 0.2328 +/- 0.0195 | **0.2507 +/- 0.0234** | 0.9576 +/- 0.0524 | **47.258 +/- 1.061** | **3.657 +/- 0.327** | **174 +/- 4** |
| Site-only | **0.2242 +/- 0.0296** | 0.2542 +/- 0.0283 | **0.9174 +/- 0.0435** | 19.746 +/- 4.208 | 3.271 +/- 0.780 | 692 +/- 157 |

The probe differences are small relative to their three-seed variation and do
not establish superiority of either objective. The geometry difference is
large: the full hierarchy raises RankMe by about `2.4x` and reduces the stable
condition number by about `4x`. Thus the new evidence does not support claiming
that the hierarchy caused the probe win. It supports the narrower mechanism:
sampled-site VICReg is sufficient for the probe improvement, while the added
terms substantially broaden and condition the pooled spectrum. Jobs
`77152`, `77154`, and `77156` trained the three seeds; their dependent
extractions, scoring, and diagnostics all completed successfully.

### Clean prediction audit and calibration

All values below use clean validation windows. Persistence skill is
`1 - MSE(prediction,target) / MSE(context,target)`; higher is better.

| Model | Full normalized MSE | Full skill | Pooled normalized MSE | Pooled skill |
|---|---:|---:|---:|---:|
| Hierarchical seed 42 | **0.0059** | **0.9923** | **0.0030** | **0.9887** |
| VICReg seed 42 | 0.0678 | 0.8844 | 0.0124 | 0.7030 |
| Site-VICReg seed 42 | 0.4783 | 0.5162 | 0.4243 | 0.3756 |
| Site-VICReg seed 44 | 0.4773 | 0.5135 | 0.3131 | 0.4731 |
| Site-VICReg seed 44, calibrated predictor | 0.2106 | 0.7853 | 0.1370 | 0.7695 |

The calibration updates only the predictor for 500 clean training steps. Its
receipt records a bitwise-unchanged encoder and lowers full and pooled
normalized MSE by 55.9% and 56.3%, respectively. It is a diagnostic and does
not create a different submitted representation.

## Final frozen selection

Validation is closed. Under the preregistered eligibility and kNN tie-break
rule, Site-VICReg seed 44 is selected with validation linear mean MSE `0.2206`
and kNN mean MSE `0.2259`. The source checkpoint, pooling rule, final
diagnostics, and no-more-tuning contract are recorded in
`FROZEN_SELECTION.md`. No protected-test result influenced this decision.

### Consolidated pilot ledger

| Family | Variant | Updates | Linear mean | kNN mean | Interpretation |
|---|---|---:|---:|---:|---|
| Required | Prediction-only | 160 | 0.3317 | 0.4559 | Collapsed control |
| Required | VICReg | 160 | 0.3063 | 0.3314 | Strong neighborhood baseline |
| Required | Legacy / corrected SIGReg | 160 | 0.3091 / 0.3207 | 0.4591 / 0.4620 | Repair alone does not improve probes |
| Proposed | Hierarchical full | 160 | 0.2283 | 0.5063 | Best early linear probe; poor kNN |
| Factorial | Dynamic only | 160 | 0.2791 | 0.4630 | Main single-term linear gain |
| Factorial | Local only | 160 | 0.3249 | 0.4594 | Little benefit alone |
| Factorial | Local + dynamic | 160 | 0.2427 | 0.4728 | Nearly recovers full linear gain |
| Architecture | Dual-head concat | 160 | 0.3167 | 0.3397 | Better kNN, severe rank collapse |
| Architecture | Correct trajectory concat | 160 | 0.3237 | 0.4578 | Does not beat shuffled/no-code controls |
| Site sweep | Site-VICReg 1.0 | 160 | 0.2404 | 0.2967 | Motivated confirmation |
| Balance | Prediction coefficient 10 | 160 | 0.3517 | 0.3557 | Prediction still weak; probes regress |
| Balance | Prediction coefficient 20 | 160 | 0.2921 | 0.3863 | Prediction improves; representation regresses |
| Separation | Covariance 1.0 / 0.5 | 160 | 0.2681 / 0.2953 | 0.3352 / 0.3542 | Lower covariance pressure does not improve the tradeoff |
| Separation | Encoder-only | 160 | 0.2324 | 0.3230 | Raw prediction improves; kNN and geometry remain weaker |
| Separation | Ramp100 | 160 | 0.2311 | 0.3471 | Nearly reproduces the original Site pilot |

The audit ledger contains at least **31 distinct short-run training
configurations** and **42 validation-scored artifacts or exported views**.
The latter count is larger because one dual-head training run produced three
views and three trajectory-code training modes produced nine views. The count
includes five required controls, five research variants, five completed
geometry screens, three missing-factorial cells, one dual-head model, three
trajectory-code modes, three Site-VICReg coefficients, two prediction-balance
pilots, two covariance pilots, and two separation pilots. It is a conservative
exposure count, not a claim that these validation observations are independent.
This repeated use is why final validation performance is reported as selected
evidence rather than an untouched generalization estimate.

## Completed post-hoc trajectory-grouped sensitivity

After the submission was frozen, a non-selective sensitivity analysis tested
whether overlapping windows drive the comparison. Sample IDs
have the form `file_id:object_id:t0`; the training data contract defines
`file_id:object_id` as one trajectory. The analysis:

1. reproduces each train-fitted probe and selects its ridge penalty or neighbor
   count once on the complete validation split, exactly as in the existing
   validation workflow;
2. freezes validation predictions before any resampling;
3. averages squared alpha and zeta errors within each trajectory and then gives
   every trajectory equal weight; and
4. uses paired trajectory-bootstrap draws to report baseline-minus-Site-VICReg
   differences and percentile intervals.

The completed analysis contains 24 clusters and 10,000 paired bootstrap draws.
Differences below are baseline MSE minus Site-VICReg MSE; positive values favor
Site-VICReg.

| Baseline | Probe | Target | Difference | 95% percentile interval |
|---|---|---|---:|---:|
| VICReg | Linear | Alpha | 0.1326 | [0.1009, 0.1633] |
| VICReg | Linear | Zeta | 0.1430 | [0.0714, 0.2219] |
| VICReg | Linear | Mean | **0.1378** | **[0.1008, 0.1777]** |
| VICReg | kNN | Alpha | 0.1867 | [0.1140, 0.2725] |
| VICReg | kNN | Zeta | 0.0847 | [-0.0094, 0.1889] |
| VICReg | kNN | Mean | **0.1357** | **[0.0710, 0.2149]** |
| Hierarchical | Linear | Alpha | -0.0031 | [-0.0147, 0.0089] |
| Hierarchical | Linear | Zeta | 0.0083 | [-0.0434, 0.0637] |
| Hierarchical | Linear | Mean | 0.0026 | [-0.0244, 0.0308] |
| Hierarchical | kNN | Alpha | 0.1095 | [0.0622, 0.1641] |
| Hierarchical | kNN | Zeta | 0.3914 | [0.2184, 0.5791] |
| Hierarchical | kNN | Mean | **0.2504** | **[0.1568, 0.3538]** |

Thus Site-VICReg's advantage over VICReg survives equal-trajectory weighting.
It remains statistically unresolved from hierarchical SIGReg under the linear
probe but retains a large kNN advantage. The analysis cannot alter the selected
seed, checkpoint, artifact, pooling, or protected-test result. It addresses
within-trajectory window dependence only; it does not remove repeated-validation
bias, supply additional training seeds, or guarantee independence between
trajectories stored in the same file. Job `77081` completed in 30 seconds, and
the saved JSON and Markdown reports passed their SHA-256 checks.

## Experiment contract

| Field | Value |
|---|---|
| Dataset | active_matter, official fixed splits |
| Frames | 4 |
| Resolution | 224 x 224 |
| Seed | 42 |
| Matched training updates | 160 |
| Validation batches during training | 20 |
| Embedding rule | Global mean over all latent site axes |
| Selection split | Validation only |
| Training commit | Record from each completed job log/checkpoint |
| Pilot scheduler | 160/160 optimizer updates in warmup |

The pilot scheduler setting makes this a controlled early-training screen, not
a convergence comparison. Confirmation resumed valid one-epoch checkpoints and
continued hierarchical SIGReg and VICReg at seeds 42, 43, and 44 to exactly
5,000 global updates; Site-VICReg was trained in its own matched confirmation
matrix. All confirmations used 100 explicit warmup updates.

## Job ledger

| Method | Training job | Extraction job | State | Runtime | Restarts |
|---|---:|---:|---|---:|---:|
| Prediction-only | 73536 | 73682 | Completed | 00:03:04 | 30 |
| VICReg | 73463 | 73688 | Completed | 00:03:03 | 28 |
| Legacy SIGReg | 73464 | 73689 | Completed | 00:02:57 | 40 |
| Corrected SIGReg | 73537 | 73690 | Completed | 00:03:03 | 14 |
| Hierarchical SIGReg | 73466 | 73691 | Completed | 00:03:22 | 12 |

## Official validation results

Lower MSE is better. Values must be copied directly from the unchanged official
scorer receipt.

| Method | Linear alpha | Linear zeta | Linear mean | Lambda | kNN alpha | kNN zeta | kNN mean | k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prediction-only | 0.1440 | 0.5194 | 0.3317 | 0.001 | 0.2412 | 0.6706 | 0.4559 | 10 |
| VICReg | 0.1371 | 0.4756 | 0.3063 | 1 | 0.0694 | 0.5933 | 0.3314 | 10 |
| Legacy SIGReg | 0.1335 | 0.4848 | 0.3091 | 0.001 | 0.2699 | 0.6483 | 0.4591 | 10 |
| Corrected SIGReg | 0.1341 | 0.5074 | 0.3207 | 0.001 | 0.2619 | 0.6621 | 0.4620 | 10 |
| Hierarchical SIGReg | 0.0704 | 0.3861 | 0.2283 | 0.01 | 0.2597 | 0.7528 | 0.5063 | 20 |

## Collapse diagnostics

| Method | RankMe | Participation ratio | Mean std | Covariance off-diagonal ratio |
|---|---:|---:|---:|---:|
| Prediction-only | 1.176 | 2.604 | 0.00011 | 0.982 |
| VICReg | 11.491 | 3.194 | 0.15157 | 0.977 |
| Legacy SIGReg | 1.262 | 2.639 | 0.00015 | 0.983 |
| Corrected SIGReg | 1.213 | 2.556 | 0.00012 | 0.982 |
| Hierarchical SIGReg | 4.920 | 1.032 | 0.06920 | 0.995 |

These diagnostics use globally pooled validation embeddings. They do not by
themselves establish whether unpooled local or transition features collapse.

## Exploratory research variants

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean | RankMe | Participation ratio |
|---|---:|---:|---:|---:|---:|---:|
| Slow-fast 0.1 | 0.0916 | 0.3780 | 0.2348 | 0.4629 | 1.980 | 1.040 |
| Slow-fast 1.0 | 0.0963 | 0.4209 | 0.2586 | 0.5341 | 2.791 | 1.027 |
| Flow-aligned | 0.2128 | 0.6661 | 0.4394 | 0.5599 | 1.949 | 1.688 |
| Innovation noisy | 0.0811 | 0.4301 | 0.2556 | 0.4858 | 8.419 | 2.143 |
| Innovation clean | 0.0880 | 0.4676 | 0.2778 | 0.4305 | 8.906 | 1.297 |

Slow-fast 0.1 nearly matches hierarchical linear MSE but remains spectrally
collapsed. Innovation-noisy gives the strongest centered geometry among the
research variants, but does not beat hierarchical on the primary metric.

## Geometry ablations

These are matched seed-42, 160-update validation screens. The optional
hierarchical global-5 extraction remained delayed during cloud provisioning;
the five completed artifacts were scored directly with the unchanged scorer.

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean | RankMe | Participation ratio |
|---|---:|---:|---:|---:|---:|---:|
| Hierarchical global + dynamic | 0.0934 | 0.4151 | 0.2542 | 0.5187 | 3.961 | 1.024 |
| Hierarchical global + local | 0.1357 | 0.5088 | 0.3222 | 0.4608 | 1.187 | 2.533 |
| Hierarchical global-only | 0.1345 | 0.5083 | 0.3214 | 0.4633 | 1.220 | 2.569 |
| Hybrid 1/1/1 | 0.0604 | 0.5108 | 0.2856 | 0.4107 | 5.882 | 1.254 |
| Hybrid global-5 | 0.0729 | 0.4386 | 0.2558 | 0.4082 | 3.253 | 1.328 |

The dynamic term accounts for most of the hierarchical linear-probe gain.
Hybrid objectives increase coordinate scale and improve kNN relative to the
original hierarchical screen, but they do not restore VICReg-like centered
geometry.

## Selection rule

Among artifacts accepted by the unchanged official scorer and containing finite
embeddings for every required ID, select the method with the lowest official
validation linear mean MSE. Break an exact tie using validation kNN mean MSE,
then the stronger label-free collapse diagnostic. Freeze this rule before viewing
test results, and do not change it in response to test performance.

## Three-seed, 5,000-update confirmation

All six runs reached exactly 5,000 global updates. Embeddings were extracted
from `checkpoint-000005000.pt` and scored together with the unchanged official
scorer in validation mode.

| Method | Seed | Linear alpha | Linear zeta | Linear mean | kNN alpha | kNN zeta | kNN mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hierarchical | 42 | 0.0567 | 0.4219 | 0.2393 | 0.1773 | 0.7790 | 0.4781 |
| Hierarchical | 43 | 0.0683 | 0.3599 | **0.2141** | 0.2336 | 0.7947 | 0.5141 |
| Hierarchical | 44 | 0.0760 | 0.4295 | 0.2527 | 0.2402 | 0.7822 | 0.5112 |
| VICReg | 42 | 0.1828 | 0.5423 | 0.3625 | 0.2526 | 0.4845 | 0.3685 |
| VICReg | 43 | 0.2372 | 0.5152 | 0.3762 | 0.3754 | 0.4380 | 0.4067 |
| VICReg | 44 | 0.1882 | 0.5581 | 0.3732 | 0.2547 | 0.5132 | 0.3840 |

Across seeds, hierarchical linear mean MSE is `0.2354 +/- 0.0196` (sample
standard deviation), compared with `0.3706 +/- 0.0072` for VICReg. VICReg has
the better kNN mean MSE: `0.3864 +/- 0.0192`, compared with hierarchical
`0.5011 +/- 0.0200`. Alpha and zeta are averaged arithmetically to obtain each
reported mean MSE.

| Method | RankMe | Participation ratio | Mean coordinate std | Condition number |
|---|---:|---:|---:|---:|
| Hierarchical, mean +/- SD | 2.861 +/- 0.115 | 1.072 +/- 0.020 | 0.4831 +/- 0.0428 | 30,656 +/- 2,090 |
| VICReg, mean +/- SD | 15.372 +/- 1.433 | 2.150 +/- 0.302 | 0.0391 +/- 0.0042 | 854 +/- 128 |

Both methods have numerical rank 128. Hierarchical nevertheless concentrates
centered variation into approximately one dominant direction, while VICReg
preserves a broader and better-conditioned spectrum. The larger hierarchical
coordinate scale is therefore not evidence of healthier geometry.

## Historical frozen validation selection (withdrawn before test access)

This record is retained for auditability only. It was superseded when the
validation phase was reopened, as documented immediately below.

- Selection timestamp: December 12, 2026, before any protected-test request.
- Selected method: hierarchical SIGReg.
- Selected seed: 43.
- Selected checkpoint: `/scratch/mjb9467/fall26/checkpoints/confirm-hierarchical-s43-74801/checkpoint-000005000.pt`.
- Selected artifact: `/scratch/mjb9467/fall26/artifacts/confirmation-hierarchical-s43.npz`.
- Primary validation metric: official linear mean MSE, `0.2141`.
- Tie-breakers, not needed: validation kNN mean MSE, then the stronger
  label-free collapse diagnostic.
- Artifact SHA-256: `b1cfc2118308879edd2e84f977de19a56dda35d3a3661643b347df261a7d7aba`.
- Validity: the scorer accepted the artifact; embeddings are finite and cover
  every required ID; its extraction and 5,000-update training jobs completed
  with exit code zero.
- Test isolation: this historical selection was withdrawn before test access;
  no test result influenced it or the later final selection.

## Validation phase reopened before test access

On December 12, 2026, the selection above was withdrawn before any protected
test access. The guarded finalization attempt stopped during local scorer-hash
verification because Burst lacked `shasum`; it did not create `audit.npz`, run
`score.py --test`, produce a receipt, or reveal a test metric. The submission
directory was verified empty before reopening validation.

The reopened candidate set is preregistered as:

- the existing full hierarchical criterion;
- hierarchical plus site-level VICReg with coefficients `0.1`, `0.5`, and
  `1.0`; and
- the existing VICReg baseline.

All candidates use the same encoder, predictor, 128-dimensional pooled
embedding, seed-42 pilot budget, resolution, optimizer, data splits, pooling,
and unchanged official validation scorer. The hybrid pilots train from scratch.

Selection rule, fixed before hybrid results are viewed:

1. A candidate is eligible only if validation linear mean MSE is at most
   `0.25`.
2. Among eligible candidates, select the lowest validation kNN mean MSE.
3. Break an exact tie using higher RankMe, then higher participation ratio.
4. No protected-test result may influence eligibility, ranking, coefficients,
   or final selection.

Dual-head and trajectory-code results remain exploratory and are not eligible
for the final artifact without their own architecture-matched baseline matrix.
