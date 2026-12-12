# Research variants

These are exploratory, label-free variants added after the deadline extension.
They do not replace the required baseline matrix, and they use the same seed,
resolution, and 160-update budget for an initial controlled comparison.

## Slow–fast channel specialization

The first 25% of latent channels are assigned a variance-normalized slowness
penalty. The remaining channels receive the transition variance floor. A sliced
variance floor over the complete representation protects both groups against
collapse.

Two runs vary only the slowness coefficient: 0.1 and 1.0.

## Flow-aligned local regularization

The Active Matter schema contains concentration, two velocity components, four
orientation components, and four strain-rate components. The pilot reads the
observed velocity channels (indices 1 and 2), transports target latent sites
with differentiable bilinear sampling, and aligns them with context sites. It
uses no alpha or zeta labels.

The displacement scale is an explicit pilot hyperparameter (`flow_scale=1`).
Because raw physical units are not calibrated to latent pixels in this first
test, results must be described as a flow-conditioned pilot rather than an
exact numerical advection scheme. The initial run disables augmentation noise.

## Difference-field innovation encoding

The shared encoder embeds the raw target-minus-context field under stop-gradient.
The predicted latent innovation is aligned to this difference embedding. This
requires structured observed change rather than variance that augmentation
noise could satisfy accidentally.

Two matched runs use `noise_std=1` and `noise_std=0` to expose sensitivity to
independent context/target noise.

## Controlled job matrix

| Variant | Slow coefficient | Noise std | Seed | Updates | Resolution |
|---|---:|---:|---:|---:|---:|
| Slow–fast 0.1 | 0.1 | 1 | 42 | 160 | 224 |
| Slow–fast 1 | 1 | 1 | 42 | 160 | 224 |
| Flow-aligned | — | 0 | 42 | 160 | 224 |
| Innovation noisy | — | 1 | 42 | 160 | 224 |
| Innovation clean | — | 0 | 42 | 160 | 224 |

Selection remains validation-only. These exploratory results must not be mixed
with the required baseline table without clearly identifying their different
noise settings and pilot status.

Each run has a dependency-driven deterministic extraction job. A CPU-only job
then evaluates all five artifacts with the protected official scorer in
validation mode. Test scoring remains reserved for the single frozen final
artifact.

## Supplementary binary ablations

A secondary matrix was submitted to isolate the hierarchical loss components:

| Ablation | Training job | Extraction job | Status |
|---|---:|---:|---|
| Dynamic only `(0,0,1)` | 74455 | 74456 | Training completed; extraction was still in progress at the time of this record. |
| Local only `(0,1,0)` | 74452 | 74453 | Not completed. Training was cancelled during repeated Burst provisioning attempts, so its dependent extraction could not run. |
| Local + dynamic `(0,1,1)` | 74457 | 74458 | Not completed. Training was cancelled during repeated Burst provisioning attempts, so its dependent extraction could not run. |

The two cancelled ablations were not rerun because the matched 5,000-update,
three-seed confirmation of hierarchical SIGReg and VICReg was prioritized under
the available time and compute budget. They must therefore be described as
planned but unobserved experiments, not as negative results. No scientific
conclusion should be drawn about the omitted local-only or local-plus-dynamic
conditions.
