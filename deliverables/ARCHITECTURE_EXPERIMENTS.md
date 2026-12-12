# Highest-priority encoder and predictor experiments

These are proposed follow-up experiments, not completed results. Any architecture
change must be compared with hierarchical SIGReg and VICReg using the same new
architecture, seed, update budget, pooling, and validation scorer.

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

## Recommended order

1. Dual global/dynamic heads: smallest change and directly motivated by results.
2. Trajectory physics code: strongest chance of isolating persistent alpha/zeta.
3. Flow-routed multi-timescale predictor: highest novelty, highest implementation risk.

Begin with matched 160-update pilots. Promote only a clearly promising variant
to 5,000 updates and three seeds. Do not use held-out test results for selection.
