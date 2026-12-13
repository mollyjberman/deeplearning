# Archived high-upside follow-up research ideas

> Historical planning document. Dual-head and trajectory-code pilots described
> here were later completed and did not pass their controls. The active result
> ledger is `deliverables/METRICS.md`; the current gated follow-up plan is
> `deliverables/ARCHITECTURE_EXPERIMENTS.md`.

These are post-submission research directions motivated by the current validation
result: hierarchical regularization gives the strongest linear probe, while
VICReg gives the strongest k-nearest-neighbor probe. That disagreement suggests
that collapse prevention and useful representation geometry remain distinct
problems.

Do not replace the current submission candidate with any of these ideas without
a completed, matched validation run. Labels must remain excluded from
representation training.

## 1. Self-supervised trajectory physics code

### Hypothesis

The governing parameters are persistent properties of a simulated trajectory.
A compact latent variable shared across several observed transitions may
therefore concentrate the hidden dynamics into a linearly accessible vector
without receiving alpha or zeta as supervision.

Infer a trajectory-level code

[
c = g(z_t, z_{t+1}, z_{t+2}, ldots)
]

and condition predictions at several horizons on it:

[
hat z_{t+k} = P(z_t, c, k).
]

### Anti-shortcut constraints

- Restrict the code to roughly 16–32 dimensions.
- Require one code to explain several starting times from the same trajectory.
- Randomize prediction horizon.
- Encourage within-trajectory code consistency and across-trajectory variance.
- Initially stop gradients through one code branch.
- Verify that the predictor uses the code with a code-shuffling ablation.

### Evaluation

Compare pooled state, physics code, and their concatenation using the unchanged
validation scorer. Also report code variance, effective rank, within-trajectory
consistency, and a shuffled-code prediction control.

### Research foundation

This is a domain-specific synthesis of JEPA latent world modeling and
trajectory-level system identification. V-JEPA 2 demonstrates predictive latent
world models conditioned on variables governing future evolution:

- V-JEPA 2: <https://arxiv.org/abs/2506.09985>

### Priority

Highest expected chance of improving alpha/zeta prediction because the proposed
code explicitly summarizes persistent dynamics.

## 2. Motion-routed, multi-timescale hierarchical JEPA

### Hypothesis

Flow information should affect the predictor's routing, not only appear in an
auxiliary loss. Short-horizon local evolution and longer-horizon abstract
evolution should be modeled at different representational levels.

### Architecture

- Preserve a spatial latent grid at the lower level.
- Advect or dynamically route local features using observed velocity.
- Predict short-horizon targets from transported local features.
- Temporally pool into a higher-level state.
- Use the higher-level state for coarser, longer-horizon predictions.
- Apply separate anti-collapse constraints at both levels.

A matched initial test should predict offsets ({1,2,4}), use flow routing at
offset 1, and use temporally pooled features at offsets 2 and 4.

### Controls

- Same-location local predictor.
- Flow-aligned auxiliary loss without architectural routing.
- Motion routing with shuffled velocity.
- Identical seed, update budget, architecture width, and scorer.

### Evaluation

Report official validation MSE, transported-feature consistency, local and
global effective rank, and error by prediction horizon.

### Research foundation

LeCun's proposed hierarchical JEPA uses detailed representations for
short-term prediction and coarser abstractions for longer horizons. The same
work specifically proposes motion-dependent displacement or routing of local
video features:

- A Path Towards Autonomous Machine Intelligence:
  <https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf#page=30>

### Priority

Strongest conceptual and physics-specific contribution, but more invasive than
the trajectory physics code.

## 3. Structured anisotropic anti-collapse

### Hypothesis

The current linear-versus-kNN disagreement may be a geometry problem rather
than simple collapse. Forcing a fully isotropic Gaussian representation could
erase physically meaningful dominant directions.

Replace the global isotropic constraint with separate controls over feature
magnitude, direction, and temporal rank:

[
R =
R_{mathrm{radius}}
+ R_{mathrm{direction}}
+ R_{mathrm{dynamic rank}}.
]

Keep the current local and dynamic regularizers unchanged initially.

### Controls

- Existing hierarchical SIGReg.
- Global PolarReg with unchanged local and dynamic terms.
- PolarReg without the dynamic term.
- A coefficient sweep chosen before examining test results.

### Evaluation

Report linear and kNN validation MSE together with effective rank, mean
standard deviation, covariance spectrum, and transition rank. The objective is
to preserve hierarchical linear accessibility while improving neighborhood
geometry.

### Research foundation

Recent work argues that SIGReg's isotropic target is overly restrictive and
proposes separately regularizing magnitude and direction:

- PolarReg: <https://arxiv.org/abs/2611.31216>

### Priority

Cheapest of the three follow-ups and directly motivated by the observed probe
disagreement.

## 4. Separate global and dynamic projection heads

### Hypothesis

The current results expose a repeatable tradeoff: VICReg preserves healthier
global geometry, while hierarchical transition regularization makes the
physical parameters more linearly accessible. Applying both constraints to one
shared vector may force incompatible geometries into the same coordinates.

Use one shared encoder followed by two projection heads:

- a global head trained with VICReg on pooled representations;
- a dynamic head trained with hierarchical transition regularization;
- a concatenated global-plus-dynamic vector for frozen-encoder scoring.

This is the single architecture experiment to prioritize if compute remains
after the fixed-architecture confirmation runs.

### Controlled initial test

- Keep the encoder, predictor, input resolution, seed, and update budget fixed.
- Keep the concatenated output dimension at 128 so improvement cannot be
  attributed only to a larger submitted embedding.
- Compare equal 64/64 heads against the existing 128-dimensional hierarchical
  and VICReg representations.
- Add head-shuffling and single-head scoring controls to determine which head
  carries alpha, zeta, neighborhood structure, and transition information.
- Apply stop-gradient and predictor connections exactly as in the corresponding
  existing objectives; neither head may receive alpha or zeta labels.

### Evaluation and success criterion

Report the unchanged validation linear and kNN MSE for each individual head and
their concatenation. Also report per-head RankMe, participation ratio,
coordinate variance, covariance spectrum, and transition effective rank. The
architecture is successful only if the concatenation preserves the
hierarchical model's linear advantage while materially approaching VICReg's
global geometry or kNN performance under matched compute.

### Priority

Highest-priority post-confirmation architecture test because it directly targets
the observed tradeoff without changing the underlying encoder capacity.

## Recommended sequence

1. Separate global and dynamic projection heads, after fixed-architecture
   confirmation.
2. Trajectory physics code.
3. Motion-routed, multi-timescale hierarchical JEPA.
4. Structured anisotropic anti-collapse.

Each experiment should use validation-only selection, matched compute, the
unchanged official scorer, label-free collapse diagnostics, and a single final
held-out test evaluation only after the method-selection rule is frozen.

