# Best model, baseline comparison, and assignment compliance

## Executive summary

The selected model is **Site-VICReg, coefficient 1.0, seed 44, trained for
5,000 updates**. It keeps the supplied convolutional JEPA architecture and
adds label-free anti-collapse constraints at pooled, local, transition, and
sampled latent-site scales. The frozen seed-44 encoder was selected using
validation only, with linear mean MSE `0.2206` and kNN mean MSE `0.2259`.

Across the matched pre-freeze three-seed confirmation, Site-VICReg has the
strongest overall frozen representation among the three confirmation methods: it substantially
outperforms VICReg on linear and kNN regression, matches hierarchical SIGReg on
linear regression, strongly outperforms it on kNN regression, and produces a
much broader and better-conditioned embedding. Its cost is weaker JEPA
prediction alignment. A
predictor-only calibration diagnostic recovers much of that prediction gap
without changing the encoder. This supports, but does not prove, that the
representation retains useful predictive information that is difficult to
optimize jointly with the original predictor.

After this validation-only selection was frozen, the single protected-test
evaluation produced linear mean MSE `0.2422` and kNN mean MSE `0.2990`
(linear alpha/zeta `0.0688`/`0.4157`; kNN alpha/zeta
`0.1136`/`0.4845`). This is held-out evidence for the selected model, not a
test-set comparison with baselines, which were intentionally not scored on
test.

Post-freeze equal-trajectory weighting strengthens the validation conclusion.
Across 24 trajectory clusters and 10,000 paired bootstrap draws, Site-VICReg's
mean advantage over VICReg is `0.1378 [0.1008, 0.1777]` for linear regression
and `0.1357 [0.0710, 0.2149]` for kNN. Against hierarchical SIGReg, the linear
difference is unresolved (`0.0026 [-0.0244, 0.0308]`), while the kNN advantage
is large (`0.2504 [0.1568, 0.3538]`). Differences are baseline minus
Site-VICReg. This analysis is post-hoc and cannot alter the frozen submission.

A second post-freeze, three-seed ablation isolates the sampled-site term. With
global, local, and dynamic coefficients set to zero, prediction plus
sampled-site VICReg obtains linear MSE `0.2242 +/- 0.0296` and kNN MSE
`0.2542 +/- 0.0283`, effectively matching the full objective. It does not match
the full model's geometry: RankMe falls from `47.258` to `19.746` and the
condition number rises from `174` to `692`. The supported mechanism is therefore
more precise than the original hypothesis: sampled-site VICReg is sufficient
for the probe gain, while the extra hierarchy substantially improves spectral
breadth and conditioning.

## What the model is

For context frames `x_c` and target frames `x_t`, the shared encoder `f` and
predictor `p` produce

\[
h_c=f(x_c),\qquad h_t=f(x_t),\qquad \hat h_t=p(h_c).
\]

The confirmed training objective is

\[
L=2L_{\mathrm{pred}}+L_{\mathrm{global}}+L_{\mathrm{local}}
+L_{\mathrm{dynamic}}+L_{\mathrm{site}}.
\]

- `L_pred` preserves the JEPA task by matching the predicted and target latent
  tensors.
- `L_global` applies corrected SIGReg to globally pooled representations.
- `L_local` applies corrected SIGReg to 256 matched prediction/target sites.
- `L_dynamic` preserves variation in context-to-target transitions.
- `L_site` applies VICReg variance and covariance regularization to 256
  matched prediction/target sites. It has no extra invariance term because
  `L_pred` already supplies alignment.

The model is called Site-VICReg because its distinguishing addition is the
variance/covariance constraint over sampled spatiotemporal latent sites. The
complete tensor definitions, sampling procedure, coefficients, and gradient
paths are recorded in [METHOD_DEFINITION.md](METHOD_DEFINITION.md).

## How it compares with the principal baselines

All values below are validation means over seeds 42, 43, and 44 after exactly
5,000 updates. Errors are sample standard deviations. Lower probe MSE and
condition number are better; higher RankMe is better.

| Method | Linear mean MSE | kNN mean MSE | RankMe | Condition number | Raw noisy prediction MSE |
|---|---:|---:|---:|---:|---:|
| Hierarchical SIGReg | `0.2354 +/- 0.0196` | `0.5011 +/- 0.0200` | `2.861 +/- 0.115` | `30,656 +/- 2,090` | **`0.0225 +/- 0.0026`** |
| VICReg | `0.3706 +/- 0.0072` | `0.3864 +/- 0.0192` | `15.372 +/- 1.433` | `854 +/- 128` | `0.0922 +/- 0.0118` |
| **Site-VICReg** | **`0.2328 +/- 0.0195`** | **`0.2507 +/- 0.0234`** | **`47.258 +/- 1.061`** | **`174 +/- 4`** | `0.9576 +/- 0.0524` |

Relative to VICReg, Site-VICReg reduces linear mean MSE by **37.2%** and kNN
mean MSE by **35.1%**. Relative to hierarchical SIGReg, its average linear MSE
is only slightly lower and the uncertainty intervals overlap, so this should
be described as a match rather than a decisive linear-probe victory. Its kNN
MSE is **50.0% lower**, its effective rank is far higher, and its condition
number is roughly **176 times lower**.

The raw noisy prediction loss is Site-VICReg's clear weakness and is not
directly comparable with downstream probe MSE. On a separate clean-window
audit, the frozen Site-VICReg seed-44 model has positive prediction skill over
persistence:

| Site-VICReg seed 44 diagnostic | Full latent | Pooled latent |
|---|---:|---:|
| Original normalized MSE | `0.4773` | `0.3131` |
| Original persistence skill | `0.5135` | `0.4731` |
| Calibrated-predictor normalized MSE | `0.2106` | `0.1370` |
| Calibrated-predictor persistence skill | `0.7853` | `0.7695` |

Calibration trained only the predictor for 500 clean training updates. The
receipt verifies that the encoder remained bit-for-bit unchanged. This is a
diagnostic result, not a different submitted representation.

## Advantages

1. **Strongest pre-freeze confirmation result.** It has the best kNN MSE and
   lowest mean linear MSE among the three pre-freeze confirmation methods,
   although the latter is statistically close to hierarchical SIGReg. The
   later site-only ablation matches these probes but not the spectral geometry.
2. **Much healthier global geometry.** RankMe increases to about `47.3`, while
   the condition number falls to about `174`. The improvement is not merely a
   larger coordinate scale.
3. **Strong local neighborhood information.** Its kNN result improves sharply
   over both baselines, suggesting that physically useful local structure is
   accessible without a learned downstream probe.
4. **Label-free training.** Alpha and zeta are never supplied to the encoder or
   predictor during representation learning.
5. **Preserves the JEPA formulation.** Full-tensor prediction remains in the
   objective; the method changes the anti-collapse criterion rather than
   replacing JEPA with supervised parameter prediction.
6. **Mechanistically interpretable tradeoff.** Frozen-encoder calibration
   improves prediction substantially, supporting an optimization-conflict
   explanation rather than complete loss of predictive information.

## Disadvantages and limitations

1. **Prediction alignment is substantially worse.** Hierarchical SIGReg and
   VICReg remain much stronger clean latent predictors, even after the
   calibration diagnostic narrows the gap.
2. **The objective is more complicated.** Five terms and several coefficients
   make causal interpretation and reproduction harder than a single baseline
   criterion.
3. **Sites are correlated.** Sampled sites from the same short trajectory
   window are not independent physical observations.
4. **Only three confirmation seeds were used.** The estimates are useful but
   still have limited statistical power.
5. **Validation-selection bias remains possible.** Many exploratory pilots
   were inspected before the final candidate was frozen.
6. **Zeta remains harder than alpha.** The model improves aggregate recovery,
   but performance is not uniform across the two physical parameters.
7. **Some ideas were only pilots.** Dual-head and trajectory-code variants did
   not pass their controls and were not expanded into the final claim.
8. **Grouped sensitivity is post-hoc.** The completed equal-trajectory analysis
   shows that the main VICReg comparison and hierarchical kNN comparison are
   not driven by unequal overlapping-window counts. It cannot undo repeated
   validation selection, replace uncertainty over more training seeds, or make
   trajectories from the same file independent.
9. **The hierarchy has no demonstrated incremental probe gain.** A matched
   post-freeze site-only objective gives statistically unresolved probe
   differences from the full objective. The additional terms are supported by
   much healthier spectral geometry, not by better downstream MSE.

## Assignment compliance

| Requirement | How the project satisfies it | Status |
|---|---|---|
| Train from scratch | All model weights are initialized and trained on the provided data; no ImageNet, CLIP, or physical-dataset pretrained weights are loaded. | Satisfied |
| Remain a JEPA | The encoder-predictor latent prediction task remains active through `L_pred`; Site-VICReg only changes and extends anti-collapse regularization. | Satisfied |
| Allowed modification scope | The work changes the anti-collapse objective and training configuration, which the brief explicitly permits. | Satisfied |
| Fewer than 100M parameters | The selected model has `2,857,968` parameters, approximately 2.86M. | Satisfied |
| Only the provided dataset | Training and evaluation use only `active_matter`; no external data are used. | Satisfied |
| Fixed data and splits | The supplied dataset and official train/validation/test split definitions are unchanged. | Satisfied |
| No validation/test training | Weight updates use the training split only. Validation was used for development and selection; test was accessed once only after the final freeze. | Satisfied |
| Frozen-encoder evaluation | The encoder is frozen before the unchanged official linear and kNN regression evaluation on normalized continuous targets. | Satisfied |
| Required comparisons | The selected method is compared with matched VICReg and hierarchical SIGReg baselines using the same architecture, pooling, update budget, seeds, and scorer. | Satisfied |
| Reproducibility | Commits, manifests, checkpoint/artifact hashes, Slurm records, environment details, and the frozen selection are archived. | Satisfied |

## Exact frozen selection

- Method: Site-VICReg, coefficient `1.0`.
- Seed: `44`.
- Updates: `5,000`.
- Embedding: deterministic global mean pooling, dimension `128`.
- Validation linear mean MSE: `0.2206`.
- Validation kNN mean MSE: `0.2259`.
- Source checkpoint:
  `/scratch/mjb9467/fall26/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt`.

Validation is closed. No later experiment may change this selection. The
authoritative freeze contract is [FROZEN_SELECTION.md](FROZEN_SELECTION.md),
the full evidence ledger is [METRICS.md](METRICS.md), and the protected result
is recorded in [FINAL_TEST_RECEIPT.md](FINAL_TEST_RECEIPT.md).

## Defensible one-paragraph description

The final model is a 2.86M-parameter convolutional JEPA trained from scratch on
the supplied active-matter training split with Site-VICReg, a label-free
objective that combines latent prediction with global, local, transition, and
sampled-site anti-collapse constraints. Across three matched 5,000-update
seeds, it gives the strongest overall frozen representation among the three
pre-freeze confirmation methods: it reduces linear and kNN validation MSE by
37.2% and 35.1% relative
to VICReg, matches hierarchical SIGReg on linear recovery, halves hierarchical
kNN MSE, and produces a substantially broader and better-conditioned frozen
embedding. Equal-trajectory weighting preserves both the VICReg advantage and
the hierarchical kNN advantage, while confirming that the hierarchical linear
comparison is a tie at the available resolution. Its disadvantage is weaker latent prediction alignment; however,
it still beats persistence on a clean audit, and predictor-only calibration
raises clean skill from about 0.51 to 0.79 without changing the encoder. The
model remains a JEPA, uses fewer than 100M parameters, uses only the provided
dataset and fixed splits, updates weights on training data only, and is
evaluated with the unchanged frozen-encoder course protocol.
