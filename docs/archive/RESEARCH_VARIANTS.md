# Archived research variants

> Historical plan and early result record. It is retained for provenance but
> is not a current status document. Use `deliverables/METRICS.md` and
> `deliverables/PROJECT_STATUS.md` for verified outcomes.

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
| Dynamic only `(0,0,1)` | 74455 | 74456 | Completed; validation linear/kNN MSE `0.2791/0.4630`. |
| Local only `(0,1,0)` | 75228 | 75229 | Completed rerun; validation linear/kNN MSE `0.3249/0.4594`. |
| Local + dynamic `(0,1,1)` | 75230 | 75231 | Completed rerun; validation linear/kNN MSE `0.2427/0.4728`. |

Together with the previously completed cells, these reruns complete the useful
global/local/dynamic factorial comparison. The dynamic term supplies most of
the linear-probe improvement, while global and local terms complement it in the
full objective.

## Proposed Site-VICReg tradeoff follow-ups

These are preregistered possibilities, not completed results. They should be
run only if the ongoing 5,000-update, three-seed confirmation of Site-VICReg
`1.0` fails to reproduce its short-pilot tradeoff. If that confirmation is
consistent, further tuning would add validation-selection risk without a clear
scientific need.

The compact 160-update follow-up matrix is:

| Candidate | Global | Local | Dynamic | Site coefficient | Site covariance weight | Site samples |
|---|---:|---:|---:|---:|---:|---:|
| Stronger Site-VICReg A | 1.0 | 1.0 | 1.0 | 1.5 | 2 | 256 |
| Stronger Site-VICReg B | 1.0 | 1.0 | 1.0 | 2.0 | 2 | 256 |
| Stronger decorrelation | 1.0 | 1.0 | 1.0 | 1.0 | 4 | 256 |
| Dynamic-heavy hybrid | 0.5 | 0.5 | 1.0 | 1.0 | 2 | 256 |

Increasing the site coefficient tests whether the monotonic pilot improvement
from `0.1` to `1.0` continues. Increasing only the covariance weight targets
the still-high off-diagonal covariance ratio. Reducing global and local SIGReg
tests whether the dynamic term can preserve the linearly accessible physical
signal while Site-VICReg supplies healthier geometry. Increasing the sampled
sites from 256 to 512 is a lower-priority stability experiment because the
sites still come from only eight batch examples and are therefore correlated.

Before observing this matrix, the promotion rule is fixed as follows:

1. require aggregate validation linear MSE at or below `0.27`;
2. among eligible candidates, select the lowest aggregate validation kNN MSE;
3. break a practical tie using higher RankMe, then participation ratio; and
4. promote at most one candidate to 5,000 updates and seeds 42--44.

More invasive possibilities--multi-scale site regularization, longer context,
multi-horizon prediction, an EMA target encoder, and flow-routed prediction--
remain future work. Each would require architecture-matched VICReg and
hierarchical controls and should not be introduced after final model freeze.
