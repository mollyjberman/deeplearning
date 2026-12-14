# Highest-priority encoder and predictor experiments

This document began as a proposal. The dual-head and trajectory-code pilots are
now completed exploratory results; the flow-routed predictor remains proposed.
Any architecture change promoted beyond a pilot must be compared with
hierarchical SIGReg and VICReg using the same new architecture, seed, update
budget, pooling, and validation scorer.

The completed post-freeze trajectory sensitivity is not an architecture
experiment, but it sharpens the target: after equal-weighting 24 trajectories,
Site-VICReg remains tied with hierarchical SIGReg on linear recovery and
clearly better on kNN, while outperforming VICReg on both probes. Future
architectures should therefore improve predictive alignment without giving up
the verified neighborhood and geometry gains.

## 1. Separate global and dynamic projection heads

**Why:** Current results show a tradeoff: hierarchical SIGReg gives the best
linear alpha/zeta MSE, while VICReg gives healthier geometry and better kNN.
Applying both pressures to one vector may force incompatible geometries into the
same coordinates.

**Change:** Keep the existing shared encoder and predictor. Add two small
projection heads to the encoder output:

- 64-dimensional global head trained with VICReg;
- 64-dimensional dynamic head trained with hierarchical transition loss;
- concatenate them into the same 128-dimensional scoring embedding.

**Test:** Score the global head, dynamic head, and concatenation separately.
Compare against matched single-head VICReg and hierarchical controls.

**Success:** Preserve hierarchical linear MSE while moving kNN and effective
rank toward VICReg. This is the highest-priority architecture experiment.

**Observed pilot outcome:** Not successful. The global, dynamic, and
concatenated views all had poor effective rank, and the concatenation did not
retain the hierarchical model's linear advantage. Because the pilot failed its
promotion criterion, the full architecture-matched control matrix was not run;
this remains an exploratory negative result rather than a definitive causal
architecture comparison.

## 2. Trajectory-level physics code

**Why:** Alpha and zeta remain constant throughout a simulation trajectory.
Pooling one short window may miss the persistent dynamical signature that
identifies them.

**Change:** Add a small predictor-side aggregator that observes several encoded
transitions and produces a 16- or 32-dimensional trajectory code. Condition
multi-horizon latent prediction on this code. The code receives no labels.

**Controls:**

- score the ordinary pooled state, physics code, and their concatenation;
- shuffle codes between trajectories to verify that the predictor uses them;
- require consistency across different windows from the same trajectory; and
- preserve variation between trajectories to prevent code collapse.

**Success:** Improve both alpha and zeta validation MSE without reducing
prediction quality or collapsing the code. This is the experiment most directly
aligned with identifying persistent physical parameters.

**Observed controlled outcome:** Not successful. All nine correct, shuffled,
and no-code base/code/concatenation cells completed. Correct conditioning did
not consistently beat shuffled or no-code controls, so there is no convincing
evidence that the code isolated persistent physics rather than incidental
trajectory information.

## 3. Flow-routed multi-timescale predictor

**Why:** The current predictor treats motion implicitly. Active matter provides
observed velocity fields, and short-term local motion differs from longer-term
global evolution.

**Change:** Preserve a spatial latent grid at an intermediate encoder layer.
Use observed velocity to route or warp local features for the shortest horizon.
Use a pooled higher-level latent for longer horizons. Predict offsets 1, 2, and
4 with separate lightweight predictor heads and anti-collapse constraints at
both levels.

**Controls:**

- same-location prediction versus velocity-routed prediction;
- true velocity versus shuffled velocity;
- single-horizon versus multi-horizon prediction; and
- matched encoder width, output dimension, and compute.

**Success:** Improve validation MSE and transported-feature consistency while
maintaining healthy local and global effective rank. This is the most
physics-specific experiment, but also the most invasive.

## 4. Conditional prediction follow-ups

These experiments are gated by the clean, scale-normalized prediction audit.
They must not be launched merely because raw noisy-validation MSE is large.

### Frozen-encoder predictor calibration

Freeze the confirmed Site-VICReg encoder, reset or resume only the predictor,
disable every anti-collapse term, and train the predictor for 250--500 updates
on the training split. This cannot change the submitted representation or its
probe scores. It tests whether a fixed Site-VICReg representation becomes
predictable when the target stops moving. Report it as calibration, not as a
new anti-collapse result.

### Causal noise pilot

The implemented post-freeze pilot crosses Site-VICReg, VICReg, and hierarchical
SIGReg with two policies at seed 42 for 160 updates: fully clean inputs, and
raw context noise `0.1` with an exactly clean target. All six cells use the
same architecture, update budget, pooling, extraction, and validation scorer.
Site-VICReg retains its submitted `prediction_target` scope so the comparison
isolates the noise policy rather than confounding it with a loss-scope change.
The legacy shared `noise_std` remains backward compatible; new per-stream
settings are explicit and deterministic. Clean frozen embeddings are used for
the downstream probes.

This experiment is labelled post-hoc and cannot change the frozen model or
`audit.npz`. Because `0.1` is in raw field units and only one short-run seed is
used, it is a mechanism check rather than a robustness or superiority claim.
Any promotion would require replication and still may not reopen the protected
test split.

### Predictable cross-covariance

If marginal Site-VICReg is still the failure mechanism, standardize coarse
predicted and target sites, form `C = P_bar.T @ T_bar / N`, and penalize both
`(diag(C)-1)^2` and off-diagonal correlation. This rewards variation shared
between prediction and target rather than unpredictable marginal variance. It
should replace the existing anti-collapse stack in one matched pilot, not be
added as another unnormalized penalty.

### Sampled-site VICReg-only causal comparator — completed post-freeze

The cleanest causal ablation removes global SIGReg, local SIGReg, and the
transition variance term while retaining the confirmed JEPA prediction loss
and sampled-site VICReg term:

\[
L = 2L_{\mathrm{pred}} + L_{\mathrm{site}},
\qquad
L_{\mathrm{site}} = 40L_{\mathrm{var}} + 2L_{\mathrm{cov}}.
\]

It uses 256 matched prediction/target sites, the supplied encoder and
predictor, 224 resolution, batch size 8, a 100-update warmup, 5,000 total
updates, and seeds 42--44. The experiment is a post-freeze explanation test:
it cannot alter `audit.npz`, the selected checkpoint, or the protected-test
receipt. If it matches the full Site-VICReg objective, the sampled-site term
explains the confirmed improvement and the hierarchy should not receive causal
credit. If it is materially worse across seeds, the result supports an added
contribution from the multiscale terms. The guarded launcher is
`scripts/submit_posthoc_site_only_confirmation.sh`.

All three seeds completed at 5,000 updates. The site-only objective obtains
linear MSE `0.2242 +/- 0.0296`, kNN MSE `0.2542 +/- 0.0283`, RankMe
`19.746 +/- 4.208`, and condition number `692 +/- 157`. The full objective
obtains `0.2328 +/- 0.0195`, `0.2507 +/- 0.0234`, `47.258 +/- 1.061`, and
`174 +/- 4`, respectively. The probe results are effectively tied; the full
hierarchy has substantially healthier spectral geometry. The hierarchy should
therefore receive credit for conditioning, not a demonstrated incremental
probe gain beyond sampled-site VICReg.

### Mean-plus-standard-deviation pooling

As a secondary representation audit, concatenate each channel's site mean and
site standard deviation. The resulting 256-dimensional embedding remains below
the assignment limit and may expose spatial dispersion relevant to zeta. Apply
the same deterministic pooling to Site-VICReg, VICReg, and hierarchical
controls; never alter only the selected artifact.

## Recommended order

The historical order was dual heads, trajectory code, then flow routing. The
first two have now failed their pilot controls, and flow routing is not a
priority. The current decision order is:

1. Complete the read-only clean prediction audit.
2. Freeze Site-VICReg seed 44 if its clean pooled prediction is healthy.
3. Otherwise test frozen-encoder predictor calibration.
4. Only after a confirmed clean failure, run the causal noise pilot.
5. Reserve predictable cross-covariance and alternative pooling for matched
   controls and replication.

Promote only a clearly promising variant to 5,000 updates and three seeds. Do
not use held-out test results for selection.
