# Site-Level Anti-Collapse Regularization for Physical JEPA Representations

> Active report source. Validation is closed, the selection is recorded in
> `FROZEN_SELECTION.md`, and test was evaluated once after the freeze. It was
> not used for selection.

## Abstract

We study label-free representation learning for active-matter dynamics with a
Joint-Embedding Predictive Architecture (JEPA). The encoder is trained without
the physical parameters alpha and zeta. We compare prediction-only training,
VICReg, supplied and corrected SIGReg controls, hierarchical SIGReg, and a
Site-VICReg extension that regularizes sampled latent sites. In matched
5,000-update confirmations over seeds 42--44, Site-VICReg obtains validation
linear mean MSE `0.2328 +/- 0.0195` and kNN mean MSE
`0.2507 +/- 0.0234`, improving VICReg's `0.3706 +/- 0.0072` and
`0.3864 +/- 0.0192`. Its pooled effective rank is `47.258 +/- 1.061`, compared
with `15.372 +/- 1.433` for VICReg and `2.861 +/- 0.115` for hierarchical
SIGReg. Site-VICReg also has higher raw latent prediction MSE on independently
noise-augmented validation windows. Because that measure is confounded by
unpredictable target noise and latent scale, we audit clean normalized
prediction separately. Site-VICReg beats persistence, and predictor-only
calibration recovers much of its alignment gap without changing the encoder.
In a post-freeze analysis that equal-weights 24 trajectories, Site-VICReg's
linear and kNN advantages over VICReg remain positive under paired cluster
bootstrap intervals; it remains tied with hierarchical SIGReg on linear probes
and clearly better on kNN.
A separate post-freeze three-seed ablation finds that prediction plus the
sampled-site term alone matches the full objective's probes but not its much
healthier spectral geometry. This narrows the mechanism claim: the site term
is sufficient for probe recovery, while the hierarchy improves conditioning.
No protected-test result influenced model development or selection. The single
post-freeze test evaluation of Site-VICReg seed 44 produced linear mean MSE
`0.2422` and kNN mean MSE `0.2990`.

## 1. Problem and constraints

- Train a JEPA from scratch on the fixed active-matter training split.
- Exclude alpha and zeta from representation learning.
- Freeze the encoder for downstream evaluation.
- Compare prediction-only, VICReg, and SIGReg under identical conditions.
- Export deterministic embeddings with dimension at most 1024.
- Select methods with validation only and reserve test evaluation until frozen.

## 2. Method

### 2.1 JEPA prediction objective

Each sample contains four context frames followed by four target frames. A
shared convolutional encoder maps both windows into latent tensors, and a
convolutional predictor maps the context latent to the target-latent shape. The
prediction objective is mean squared error over the complete latent tensor.
For comparability with the supplied architecture, gradients flow through both
shared-encoder branches; no momentum encoder or target stop-gradient is added.
The encoder has 2,056,304 parameters and the predictor has 801,664, for
2,857,968 trainable model parameters in total, well below the 100-million limit.

### 2.2 Baselines

Prediction-only uses only latent MSE and therefore admits a constant solution.
The supplied VICReg baseline treats latent sites as observations and channels
as features, then applies invariance, coordinate-variance, and covariance
terms. Legacy SIGReg preserves the supplied behavior: it flattens each latent
video into one feature vector and reconstructs its projection object on every
call. Corrected SIGReg instead treats sites as observations, retains advancing
projection state in checkpoints, and matches sliced empirical characteristic
functions to a standard Gaussian. Legacy behavior remains a named control so
the repair is not presented as the proposed contribution.

### 2.3 Hierarchical and Site-VICReg objective

The proposed objective adds independently weighted global, local, and dynamic
views to latent prediction. Global SIGReg acts on one pooled vector per window.
Local SIGReg acts on a deterministic bounded sample of spatial latent sites.
Because the final encoder has temporal length one, the dynamic variance floor
acts on context-to-target window transitions, `prediction-context` and
`target-context`, rather than adjacent final-layer frames. Coefficient 1 is an
initial controlled setting, not a claimed optimum. Independent context/target
augmentation noise also contributes to these transitions, so the present
results establish transition sensitivity under augmentation rather than
isolating physical motion; a matched zero-noise sensitivity run is required
for the stronger interpretation.

Site-VICReg adds variance and covariance regularization over 256 matched latent
sites from the prediction and target tensors. The full confirmed objective and
its gradient paths are specified in `METHOD_DEFINITION.md`. This site-level
term is the project extension that produced the confirmed probe and geometry
improvements; the underlying VICReg formulas remain credited baseline work.

### 2.4 Relation to SVReg

SVReg floors variance along random latent projections and emphasizes smooth
latent geometry. Slow SVReg adds slow channels and a gated residual predictor
to preserve slowly changing content. Our method instead evaluates collapse at
global, local, and transition views of a spatiotemporal physics encoder. This
work appeared near the project deadline and is discussed as related work rather
than retroactively claimed as an evaluated baseline.

## 3. Experimental protocol

- Dataset: active_matter with fixed official splits and four-frame windows.
- Input resolution: 224 x 224.
- Architecture: identical encoder and predictor for all methods.
- Preliminary budget: seed 42, 160 optimizer updates, 20 validation batches.
- Scheduler caveat: the preliminary configuration requested two warmup epochs
  while running for one 160-update epoch. Warmup was clamped to all 160
  updates, so these experiments are fair matched screens but never entered the
  cosine-decay phase and must not be described as converged training.
- Embedding: deterministic mean over every latent site axis.
- Scorer: unchanged official `score.py`, in validation mode during selection.
- Infrastructure: one A100 per run and atomic checkpoints under scratch.

## 4. Results

### Final experiment table

| Method (5,000 updates) | Linear mean | kNN mean | Raw noisy prediction MSE | RankMe | Condition |
|---|---:|---:|---:|---:|---:|
| Hierarchical | 0.2354 +/- 0.0196 | 0.5011 +/- 0.0200 | **0.0225 +/- 0.0026** | 2.861 +/- 0.115 | 30,656 +/- 2,090 |
| VICReg | 0.3706 +/- 0.0072 | 0.3864 +/- 0.0192 | 0.0922 +/- 0.0118 | 15.372 +/- 1.433 | 854 +/- 128 |
| Site-VICReg | **0.2328 +/- 0.0195** | **0.2507 +/- 0.0234** | 0.9576 +/- 0.0524 | **47.258 +/- 1.061** | **174 +/- 4** |

Values are validation means and sample standard deviations over seeds 42, 43,
and 44. Alpha and zeta are averaged arithmetically for each aggregate probe.
The per-seed results and complete pilot ledger are in `METRICS.md`.

### Post-hoc trajectory-grouped sensitivity

After selection and the single protected-test evaluation were frozen, we
recomputed validation errors by first averaging within each of 24 trajectories
and then equal-weighting trajectories. Existing train-fitted probes and their
full-validation hyperparameters were preserved. A 10,000-draw paired trajectory
bootstrap reports `baseline MSE - Site-VICReg MSE`, so positive values favor
Site-VICReg.

| Baseline | Probe | Mean difference | 95% percentile interval |
|---|---|---:|---:|
| VICReg | Linear | 0.1378 | [0.1008, 0.1777] |
| VICReg | kNN | 0.1357 | [0.0710, 0.2149] |
| Hierarchical SIGReg | Linear | 0.0026 | [-0.0244, 0.0308] |
| Hierarchical SIGReg | kNN | 0.2504 | [0.1568, 0.3538] |

The Site-VICReg advantage over VICReg therefore survives equal-trajectory
weighting for both probes. Its linear comparison with hierarchical SIGReg is
unresolved, while its kNN advantage remains large. This sensitivity analysis
reduces the concern that unequal overlapping-window counts drive the result;
it does not remove repeated-validation selection bias or make trajectories in
the same file independent.

### Held-out test result

After the method, seed, checkpoint, and pooling rule were frozen, the official
scorer was invoked once on the selected Site-VICReg seed-44 artifact.

| Split | Linear alpha | Linear zeta | Linear mean | kNN alpha | kNN zeta | kNN mean |
|---|---:|---:|---:|---:|---:|---:|
| Test | 0.0688 | 0.4157 | **0.2422** | 0.1136 | 0.4845 | **0.2990** |

This measures held-out generalization of the selected representation. It is
not a test-set baseline comparison because baseline artifacts were not scored
on test. The exact receipt and hashes are in `FINAL_TEST_RECEIPT.md`.

![Confirmed probe and prediction tradeoff](figures/confirmed_tradeoff.png)

### Research narrative

The experiments reveal three regimes. The supplied baselines show that VICReg
preserves neighborhoods better than prediction-only or SIGReg, but does not
make the physical parameters especially accessible. Hierarchical SIGReg adds
global, local, and transition constraints. Factorial ablations identify the
dynamic term as the main source of its linear-probe improvement, while its low
prediction error confirms a strong predictive JEPA. That gain is narrow:
global pooling is poorly conditioned and kNN is worse than VICReg.

Site-VICReg regularizes the latent-site population directly. Across the three
pre-freeze confirmation methods it has the best linear and kNN probe MSE,
highest effective rank, and lowest condition number. Its raw noisy-validation
latent prediction MSE is large, but that quantity is confounded by independently
sampled target noise and objective-dependent latent scale. Increasing the prediction coefficient
repairs part of the raw error in pilots but gives back the downstream benefit,
so coefficient scaling alone is not sufficient. Reducing covariance pressure
and ramping the site term did not improve the tradeoff. Encoder-only
regularization lowered raw prediction MSE and preserved the linear probe but
worsened kNN and remained poorly conditioned at 160 updates. Dual heads remain
low-rank, and correct trajectory conditioning does not beat shuffled or
no-code controls. The completed clean audit shows positive Site-VICReg
prediction skill but weaker alignment than VICReg and hierarchical SIGReg.
Predictor-only calibration lowers full and pooled normalized MSE by about 56%
while preserving the encoder bit-for-bit. This is consistent with much of the
gap arising during joint optimization rather than from missing predictable
information, but the diagnostic does not prove that causal account.

The matched post-freeze site-only comparator provides the cleanest component
test. Removing global SIGReg, local SIGReg, and dynamic variance gives linear
MSE `0.2242 +/- 0.0296` and kNN MSE `0.2542 +/- 0.0283`, compared with
`0.2328 +/- 0.0195` and `0.2507 +/- 0.0234` for the full objective. These probe
differences are unresolved with three seeds. The full objective nevertheless
has RankMe `47.258 +/- 1.061` versus `19.746 +/- 4.208`, and condition number
`174 +/- 4` versus `692 +/- 157`. Sampled-site VICReg is therefore sufficient
for the observed probe gain, whereas the added hierarchy is supported for
spectral breadth and conditioning, not an additional probe improvement. This
analysis occurred after the submission freeze and cannot alter the selected
checkpoint or protected result.

![Confirmed embedding geometry](figures/confirmed_geometry.png)

![Matched pilot landscape](figures/pilot_tradeoff_landscape.png)

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean | Runtime |
|---|---:|---:|---:|---:|---:|
| Prediction-only | 0.1440 | 0.5194 | 0.3317 | 0.4559 | 00:03:04 |
| VICReg | 0.1371 | 0.4756 | 0.3063 | 0.3314 | 00:03:03 |
| Legacy SIGReg | 0.1335 | 0.4848 | 0.3091 | 0.4591 | 00:02:57 |
| Corrected SIGReg | 0.1341 | 0.5074 | 0.3207 | 0.4620 | 00:03:03 |
| Hierarchical | **0.0704** | **0.3861** | **0.2283** | 0.5063 | 00:03:22 |

Hierarchical SIGReg improves linear mean MSE by 25.5% relative to VICReg, but
VICReg gives substantially lower kNN mean MSE (0.3314 versus 0.5063). All
values are single-seed, short-budget validation results and are not evidence
of convergence or seed-level statistical significance.

Among five exploratory variants, slow-fast 0.1 nearly matches hierarchical
linear MSE (0.2348 versus 0.2283) but retains a centered participation ratio of
only 1.040. Innovation-noisy gives a weaker linear MSE of 0.2556 but the
healthiest centered geometry among research variants, with participation ratio
2.143. Flow-aligned performs worst on both probes. These results motivate a
hybrid that combines global VICReg with local SIGReg and a transition variance
floor.

### 5,000-update confirmation

Three matched seeds confirm the probe tradeoff. Hierarchical SIGReg obtains
linear mean MSE `0.2354 +/- 0.0196`, compared with `0.3706 +/- 0.0072` for
VICReg. VICReg obtains kNN mean MSE `0.3864 +/- 0.0192`, compared with
hierarchical `0.5011 +/- 0.0200`. These are means and sample standard deviations
over seeds 42, 43, and 44; each aggregate MSE is the arithmetic mean of alpha
and zeta MSE.

## 5. Collapse diagnostics

Globally pooled validation embeddings reveal different failure modes.
Prediction-only and both SIGReg implementations have mean coordinate standard
deviation near 0.0001. Hierarchical SIGReg raises mean standard deviation to
0.06920 and RankMe to 4.920, but its centered participation ratio is 1.032 and
its covariance off-diagonal ratio is 0.995, indicating that most centered
variation occupies approximately one dominant direction. VICReg gives RankMe
11.491, participation ratio 3.194, mean standard deviation 0.15157, and an
off-diagonal ratio of 0.977. Thus hierarchical SIGReg makes the physical
parameters more linearly accessible without producing the healthiest global
geometry. Unpooled spatial and transition diagnostics remain necessary before
making claims about local or dynamic collapse.

The confirmed geometry difference is also consistent. Hierarchical has RankMe
`2.861 +/- 0.115` and participation ratio `1.072 +/- 0.020`, whereas VICReg has
RankMe `15.372 +/- 1.433` and participation ratio `2.150 +/- 0.302`. All six
embeddings have numerical rank 128. Hierarchical regularization therefore makes
the physical parameters more linearly accessible while concentrating most
centered variation into a narrow subspace; VICReg distributes information more
broadly and supports better neighborhood regression.

## 6. Reliability and reproducibility

Atomic full-state checkpoints contain the encoder, predictor, loss-module
state, optimizer, scheduler, counters, resolved configuration, source metadata,
and Python/NumPy/PyTorch/CUDA random states. Slurm jobs request requeue support,
and deterministic extraction verifies architecture compatibility, finite
embeddings, unique sample IDs, and the 1024-dimensional limit before an atomic
NPZ write. Job IDs, validation receipts, per-seed confirmation results, and
artifact hashes are recorded in `METRICS.md`. Hierarchical seed 43 was
temporarily frozen before validation was reopened, but no protected-test score
was accessed and that choice is no longer current. Site-VICReg seed 44 is now
frozen under the recorded selection rule, and validation is closed. The exact
checkpoint, pooling rule, diagnostics, and no-more-tuning contract are recorded
in `FROZEN_SELECTION.md`.

## 7. Limitations and conclusion

- Preliminary screens use one seed and a matched short compute budget; the
  final comparison uses three seeds and 5,000 updates.
- The 160-update screens are warmup-only. Confirmation used separate matched
  runs with 100 explicit warmup updates. A launcher initially stopped those
  runs at one 1,618-update epoch; full-state continuation preserved those valid
  updates and stopped every run at exactly 5,000 global updates.
- Coefficients were not exhaustively tuned.
- Research variants remain exploratory until matched scoring and diagnostics
  complete; they do not retroactively alter the required baseline comparison.
- Test metrics were obtained once, only after the selection rule was frozen.
- Repeated inspection of validation scores across many pilots creates
  selection bias; the final validation result is not an untouched estimate.
- Only three seeds were used for the long confirmation.
- A post-freeze site-only ablation matches the full objective's probe scores,
  so the present evidence cannot attribute downstream recovery to the global,
  local, or dynamic additions. Their clear measured benefit is healthier
  pooled spectral geometry.
- Windows and latent sites drawn from the same physical trajectory are
  correlated, so they are not independent samples.
- A completed post-freeze, trajectory-grouped validation sensitivity analysis
  shows that the VICReg advantages and hierarchical kNN advantage survive equal
  weighting of 24 trajectories. It is explicitly post-hoc, cannot alter
  selection, and does not make trajectories from a shared simulation file
  independent.
- Zeta remains harder to recover than alpha for every leading confirmed model.
- Some older exploratory runs predate component-level prediction logging and
  cannot support the same loss-decomposition audit.
- Site-VICReg's best frozen representation has weaker clean predictive
  alignment than VICReg and hierarchical SIGReg, although it beats persistence.
  Predictor-only calibration recovers much of the gap without changing the
  encoder, so the diagnostic does not alter the submitted representation.
- Burst provisioning produced many environment-retrieval requeues and delayed
  starts. Restart counts are preserved separately from useful training time.
- Flow routing was exploratory and was not calibrated against a physical flow
  estimator or ground-truth transport field.
- Dual-head controls were not expanded to multiple seeds or full
  architecture-matched baselines after the pilot remained severely low-rank.

The confirmed result is a reproducible representation win with a prediction
caveat rather than a universal win. Hierarchical SIGReg has the lowest raw
noisy-validation prediction MSE but concentrates global variation into a
narrow subspace. Among the pre-freeze confirmation methods, Site-VICReg is the
strongest frozen representation on both probes and global geometry. The clean audit
establishes positive prediction skill, and frozen-encoder calibration supports
the interpretation that joint optimization explains a large part of the
remaining gap; it does not prove that interpretation. The completed covariance,
encoder-only, and ramp pilots do not displace the three-seed confirmed
candidate. Equal-trajectory weighting supports the comparison with VICReg and
the kNN comparison with hierarchical SIGReg, while appropriately narrowing the
linear claim against hierarchical SIGReg to statistical equivalence at the
available resolution. The site-only causal ablation further narrows the method
claim: sampled-site VICReg explains the probe improvement at the available
resolution, while the full hierarchy explains the strongest geometry result.

## Statement of Contributions

Molly Berman independently designed the project direction, made experimental
decisions, implemented and tested the criteria, ran the NYU Burst experiments,
and interpreted the results.

## Use of LLM Tools

OpenAI Codex assisted with code review, debugging, test-writing, experiment
orchestration, documentation drafting, and analysis organization. Molly Berman
reviewed the changes, executed the experiments, verified numerical statements
against saved outputs, and is responsible for the final claims and references.
No LLM output or synthetic data was used as representation-training data.
