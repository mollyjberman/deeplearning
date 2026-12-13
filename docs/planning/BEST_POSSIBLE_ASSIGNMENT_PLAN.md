# Research Plan for the Strongest Possible Final Project

> Historical planning document. It predates the completed experiment matrix.
> Use `deliverables/PROJECT_STATUS.md`, `deliverables/METRICS.md`, and
> `deliverables/SUBMISSION_CHECKLIST.md` for current decisions.

## Preventing Representation Collapse in Active-Matter JEPAs

This document translates the official project brief, supplied code, coursework, and current anti-collapse literature into a rigorous execution plan. It is a research plan, not a claim that the proposed method will outperform every baseline. The strongest submission will make one well-motivated contribution, compare it fairly with difficult baselines, diagnose failures, and be completely reproducible.

## 1. Project objective

Train a Joint-Embedding Predictive Architecture (JEPA) from scratch on the fixed `active_matter` training split. The encoder must learn without the physical labels \(\alpha\) and \(\zeta\). After training, freeze the encoder and test whether its embeddings expose those continuous parameters to:

1. a single linear regression layer; and
2. k-nearest-neighbor regression.

The central research question should be:

> Can an anti-collapse criterion that protects global, local, and temporal variation learn more physically informative active-matter representations than VICReg, SIGReg, and prediction alone?

This question is narrower and more defensible than claiming to solve representation collapse generally.

## 2. Non-negotiable assignment constraints

The following rules come directly from `project.pdf` and `score.py`.

- Use only the supplied `active_matter` dataset and its fixed train/validation/test splits.
- Train every encoder and predictor from random initialization. No pretrained weights.
- Never use \(\alpha\) or \(\zeta\) in representation learning or anti-collapse training.
- Keep the model a JEPA: predict a target representation from a context representation.
- The model must have strictly fewer than 100 million parameters.
- Train weights only on the training split.
- Use validation for coefficients, architecture decisions, early stopping, and model selection.
- Use test only once the method and checkpoint-selection rule are frozen.
- Freeze the backbone for evaluation.
- Evaluate continuous, z-scored \(\alpha\) and \(\zeta\) with MSE using both ridge/linear regression and kNN regression.
- Do not use classification, an MLP probe, attentive pooling, backbone fine-tuning, or unsupervised updates on validation/test data.
- Export one embedding for every expected sample ID. The embedding dimension must be at most 1024.
- Include prediction-only, VICReg, and SIGReg baselines.
- If the encoder or predictor changes, rerun all baselines with that same architecture.
- Use checkpoint/restart and `#SBATCH --requeue` because the cloud uses preemptible instances.
- Submit a 6–8 page ICML 2026-style report, code, configs, backbone weights, logs, evaluation script, `ENV.md`, and `requirements.txt`.

The official scorer should be copied without modification and treated as the final authority on artifact shape and evaluation.

## 3. Scientific background

### 3.1 Collapse is not one failure

The report should distinguish at least four phenomena:

1. **Complete collapse:** all inputs map to a constant.
2. **Dimensional collapse:** embeddings vary but occupy a low-rank subspace.
3. **Distributional collapse or anisotropy:** dimensions are redundant, highly unequal, or non-isotropic.
4. **Temporal/semantic collapse:** an embedding is statistically diverse but discards physical dynamics or the factors needed to recover \(\alpha\) and \(\zeta\).

This distinction explains why no single collapse statistic can establish representation quality.

### 3.2 Required baselines

#### Prediction only

\[
\mathcal L_{\mathrm{pred}}
= \frac{1}{B}\sum_i \left\|g(f(x_i))-f(y_i)\right\|_2^2.
\]

This admits the trivial constant solution and establishes whether the architecture has implicit anti-collapse behavior.

#### VICReg

VICReg combines invariance, a per-coordinate standard-deviation floor, and an off-diagonal covariance penalty:

\[
\mathcal L_{\mathrm{VICReg}}
=\lambda_s\mathcal L_{\mathrm{sim}}
+\lambda_v\mathcal L_{\mathrm{var}}
+\lambda_c\mathcal L_{\mathrm{cov}}.
\]

It is explicit and stable, but controls mainly first- and second-order statistics. It can prevent a constant representation without guaranteeing that dynamics or physical factors survive.

#### SIGReg

SIGReg samples unit directions \(a_k\), projects \(z\) to \(a_k^\top z\), and penalizes deviation of those projections from a standard Gaussian using a univariate normality statistic such as Epps–Pulley. By the Cramér–Wold principle, many one-dimensional projections constrain the multivariate distribution.

It is theoretically attractive because an isotropic Gaussian is favorable for linear and neighborhood probes. However, isotropy is rotation-invariant and therefore does not guarantee physical identifiability or temporal completeness.

### 3.3 Key literature lessons

- Whitening and Barlow Twins show that decorrelation and variance spreading can prevent trivial collapse.
- VICReg separates invariance, variance, and covariance instead of relying on architectural asymmetry.
- *Understanding Dimensional Collapse* shows why nonconstant representations can still lose dimensions.
- RankMe provides a label-free effective-rank diagnostic, but high rank is necessary rather than sufficient.
- LeJEPA motivates distribution matching to an isotropic Gaussian through random projections.
- DSReg shows that Gaussian isotropy leaves an orthogonal-rotation ambiguity and does not recover individual factors automatically.
- VICRegL shows that global and local representation geometry can require separate treatment.
- Recent temporal JEPA work indicates that globally noncollapsed embeddings may still suppress motion and dynamics.

## 4. Baseline audit required before proposing a method

Do not trust a configuration name as proof that a method is implemented correctly. Create unit tests and small synthetic tests for every loss.

The supplied baseline deserves special attention:

1. `vicreg_loss_bcs` constructs a new `BCS` object on every loss call. Its internal step counter therefore resets, which can repeat the same seeded projection directions instead of resampling them over optimization.
2. The SIGReg path flattens `(C,T,H,W)` into one very large feature vector per batch item, while the VICReg path treats spatial-temporal sites as samples and channels as features. This is not an apples-to-apples comparison.
3. SIGReg is activated only when `model.loss == "gaussian_matching"`; the provided configuration contains SIGReg coefficients but does not set that switch.

Before full training, verify these observations with tests. Preserve an exact unmodified-baseline result, then introduce a clearly named **corrected SIGReg** baseline. Do not silently modify the reference method.

### Baseline validation tests

- Constant input should produce a large anti-collapse penalty.
- Standard Gaussian input should produce a smaller SIGReg penalty than a constant, shifted, scaled, or low-rank input.
- VICReg covariance loss should rise when duplicate channels are introduced.
- Backpropagation should produce finite, nonzero gradients.
- Projection directions should actually change between successive batches in corrected SIGReg.
- Distributed and single-GPU loss normalization should agree on a controlled example.
- Loss magnitude should not change unexpectedly with batch size or latent-map resolution.
- Each method must regularize a documented tensor with an explicit definition of its sample and feature axes.

## 5. Proposed contribution

### Hierarchical Dynamics-Aware SIGReg

The recommended contribution is a hierarchical distributional criterion with three independently ablatable pieces:

\[
\mathcal L =
\mathcal L_{\mathrm{pred}}
+\lambda_G R_G
+\lambda_L R_L
+\lambda_D R_D.
\]

Use a persistent loss module and resample normalized random projection directions each optimization step.

### 5.1 Global term \(R_G\)

Pool the target latent map into one vector per simulation window and apply SIGReg across batch samples:

\[
z_i^G=\operatorname{Pool}_{t,h,w} f(y_i),
\qquad R_G=\operatorname{SIGReg}(\{z_i^G\}).
\]

This protects variation between simulation windows and aligns directly with the final exported sample embedding.

### 5.2 Local term \(R_L\)

Treat latent sites as samples and channels as features. Subsample a fixed number of sites per batch for bounded memory:

\[
Z^L=\{f(y)_{b,:,t,h,w}\}_{b,t,h,w},
\qquad R_L=\operatorname{SIGReg}(Z^L).
\]

This prevents global pooling from hiding locally collapsed channels or spatial structure. Sampling must be deterministic given the run seed and equally budgeted across methods.

### 5.3 Dynamic term \(R_D\)

Construct latent temporal innovations before temporal pooling:

\[
\Delta z_{b,t,h,w}=z_{b,t+1,h,w}-z_{b,t,h,w}.
\]

The safest first version applies a variance floor or distributional regularizer to sampled \(\Delta z\) values:

\[
R_D=R(\Delta Z).
\]

Its purpose is not to force motion to be Gaussian merely for aesthetic reasons. Its purpose is to stop an otherwise full-rank embedding from encoding only static or slowly varying content. Compare a variance-only dynamic term with dynamic SIGReg in a small ablation before selecting one.

### 5.4 Why this is appropriate for active matter

Active matter contains concentration, velocity, orientation, and strain-rate fields whose dynamics depend on active dipole strength and steric alignment. Those parameters influence temporal evolution, local structure, phase organization, and transfer between spatial scales. A criterion operating only on globally flattened tensors can miss precisely this hierarchy.

### 5.5 What not to do initially

- Do not combine five novel penalties in the main result.
- Do not change the architecture until corrected baseline losses have been evaluated.
- Do not add label-derived losses, parameter-balanced sampling based on labels, or supervised checkpoint selection.
- Do not claim that Gaussianity, rank, or isotropy proves physical understanding.
- Do not make DSReg the initial training objective; it is better used as motivation or an optional post-hoc analysis.

## 6. Representation and evaluation protocol

### 6.1 Canonical sample embedding

Define one deterministic embedding function before comparing methods. A defensible default is global average pooling of the frozen encoder's final feature map over `(T,H,W)`, yielding the final channel vector. If an additional fixed pooling rule is used, it must be identical for all methods and must not learn from labels.

Record:

- exact layer used;
- pooling operation;
- embedding dimension;
- whether context, target, or both are embedded;
- encoder train/eval mode; and
- numerical dtype.

Do not choose pooling independently for each method using test performance.

### 6.2 Official export

Create `.npz` files containing:

- `X_train`, `X_val`, `X_test` with shape `N x d`, `d <= 1024`;
- `y_train`, `y_val`, `y_test` in raw `(alpha, zeta)` order;
- Unicode-string `ids_train`, `ids_val`, `ids_test` in the loader's exact order;
- scalar integer `num_frames`.

Run the untouched official scorer on validation throughout development. Run `--test` only after freezing the final checkpoint and method.

### 6.3 Collapse diagnostics

Compute diagnostics on a fixed, label-free sample of training and validation embeddings:

- coordinate means and standard deviations;
- covariance trace and off-diagonal Frobenius norm;
- covariance/singular-value spectrum;
- numerical rank;
- RankMe/effective rank;
- participation ratio;
- largest-to-smallest stable singular-value ratio;
- held-out Epps–Pulley score using projection directions not used in training;
- temporal-difference variance and effective rank;
- context-target prediction MSE;
- representation norm distribution.

Use labels only in the official downstream regression stage. Collapse diagnostics and training losses should be interpretable without labels.

## 7. Experiment design

### Phase A: pipeline verification

Run tiny jobs on a small training subset only to check code, memory, checkpointing, export, and scoring. Subset runs are debugging experiments, not final scientific results.

Deliverables:

- deterministic data order;
- resume-from-checkpoint test;
- valid `.npz` accepted by `score.py`;
- parameter count;
- peak VRAM estimate;
- one-batch and short-run loss tests.

### Phase B: canonical baseline comparison

Use the supplied architecture and identical training settings for:

| Run | Prediction | Anti-collapse |
|---|---:|---|
| B0 | yes | none |
| B1 | yes | supplied VICReg |
| B2 | yes | supplied SIGReg/BCS, preserved exactly |
| B3 | yes | corrected SIGReg |

The supplied SIGReg run is necessary for transparency; the corrected version is necessary for a scientifically meaningful baseline.

Use at least three fixed seeds for the serious baseline comparison if compute permits. Report mean and standard deviation, not only the best run.

### Phase C: method ablations

Keep the same architecture and training budget:

| Run | Global | Local | Dynamic |
|---|---:|---:|---:|
| A0 | yes | no | no |
| A1 | no | yes | no |
| A2 | yes | yes | no |
| A3 | yes | no | yes |
| A4 | yes | yes | yes |

If the full factorial design is too expensive, use one seed for screening and three seeds only for B0/B1/B3, the best proposed version, and one critical ablation.

### Phase D: limited coefficient search

Avoid a giant grid. Select logarithmically spaced values using validation only. For example:

- global/local/dynamic coefficients: `{0.01, 0.1, 1.0}` after normalizing component magnitudes;
- random projections: `{16, 64, 256}` for screening, with 1024 only if justified by results and cost;
- local sampled sites: `{256, 1024, 4096}`;
- frame count: keep 4 initially; test another value only after the loss study is stable.

Log raw component magnitudes so coefficient choices can be explained rather than presented as magic numbers.

### Phase E: architecture changes only if evidence demands them

If all criteria fail for the same clear architectural reason, make one limited change, such as predictor capacity or latent dimension. Then rerun the core baselines with the changed architecture. Otherwise retain the supplied network: methodological clarity is more valuable than parameter count.

### Phase F: final evaluation

Before touching test:

1. Freeze source revision, environment, config, seed list, embedding rule, and checkpoint-selection rule.
2. Select the final checkpoint using validation only.
3. Produce final embeddings for all splits.
4. Verify IDs, shapes, finiteness, and dimension.
5. Run official validation scoring and archive its output.
6. Run official test scoring once for final reporting.
7. Save the receipt lines printed by `score.py`.

## 8. Fairness rules for all comparisons

Hold constant unless explicitly ablated:

- encoder and predictor;
- initialization distribution;
- data windows and frame count;
- batch size and effective/global batch size;
- optimizer, learning-rate schedule, epochs, weight decay, and precision;
- data augmentation/noise;
- checkpoint-selection rule;
- embedding extraction and pooling;
- probe implementation and official scorer;
- seed set;
- GPU type where practical.

Report both optimization steps and number of processed samples. Spot-instance restarts must not silently duplicate or skip training steps.

## 9. Statistical analysis and figures

### Essential results table

For every principal method report:

- parameter count;
- GPU hours and peak memory;
- validation linear MSE for \(\alpha\), \(\zeta\), and mean;
- validation kNN MSE for \(\alpha\), \(\zeta\), and mean;
- selected ridge penalty and \(k\);
- effective rank;
- temporal-difference effective rank;
- held-out Gaussianity statistic;
- mean ± standard deviation across seeds.

### Strong figures

1. Training curves for prediction and anti-collapse components.
2. Ordered singular-value spectra for no-reg, VICReg, corrected SIGReg, and the proposed method.
3. Effective rank versus downstream MSE, with the explicit warning that correlation is not causation.
4. Temporal-difference spectrum or variance by method.
5. Linear and kNN MSE with seed-level points and error bars.
6. Compute/performance plot if methods differ materially in cost.

Optional qualitative plots may show PCA/UMAP colored by labels, but these are post-hoc visualizations and not evidence by themselves. Never tune the representation using test-label plots.

## 10. Failure analysis

The report should answer these questions even if the proposed method does not win:

- Did prediction-only collapse completely or merely lose dimensions?
- Did VICReg maintain coordinate variance but still suppress temporal differences?
- Did SIGReg improve Gaussianity without improving physical-parameter regression?
- Did local regularization preserve fine-scale variation but hurt global linear accessibility?
- Did dynamic regularization improve \(\alpha\) and \(\zeta\) equally?
- Did kNN and linear probes disagree, suggesting nonlinear local geometry?
- Was performance sensitive to batch size or number of random projections?
- Did a method consume materially more memory or GPU time?

A well-supported negative result is stronger than a leaderboard improvement with no mechanism.

## 11. Reproducible engineering pipeline

### Repository structure

```text
configs/
  baselines/
  ablations/
jobs/
  train.slurm
  extract.slurm
physics_jepa/
  losses/
scripts/
  train.py
  extract_embeddings.py
  diagnose_embeddings.py
  score_all.sh
tests/
  test_losses.py
  test_export.py
artifacts/
  README.md
ENV.md
requirements.txt
```

### Every run must record

- Git commit and dirty-worktree status;
- complete resolved configuration;
- seed;
- hostname, GPU model, CUDA and PyTorch versions;
- start/end time and GPU hours;
- parameter count and peak VRAM;
- training/validation losses;
- checkpoint path and resume history;
- final embedding artifact fingerprint;
- official score output.

Use Weights & Biases if reliable, but also write local machine-readable logs. External tracking must not be the only copy of an experiment.

### Slurm requirements

Every production script should include:

```bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --requeue
```

Handle `SIGTERM`/preemption if possible, save periodic checkpoints under `/scratch/$USER`, and test resumption before expensive runs. Do not keep an idle interactive GPU session open.

## 12. Compute-budget strategy

Each student has 300 GPU hours. Good research design should use only a fraction until the pipeline is trustworthy.

Suggested order:

1. CPU/unit tests and tiny GPU smoke tests.
2. One-seed short baseline runs.
3. One-seed full baseline runs.
4. Cheap ablation screening.
5. Three-seed confirmation of only the important methods.
6. Final embedding extraction and scoring.

Track failed and interrupted runs too. Compute accounting in the report should include all meaningful experimentation, not only successful jobs.

## 13. Recommended report structure (6–8 ICML pages)

### 1. Introduction

- Define the physical and representation-learning problem.
- Distinguish complete, dimensional, and temporal collapse.
- State one testable hypothesis.
- List contributions precisely.

### 2. Related work

- JEPA and latent prediction for physical simulations.
- Whitening, Barlow Twins, VICReg.
- dimensional collapse and RankMe.
- LeJEPA/SIGReg and isotropic Gaussian matching.
- global/local and temporal collapse.
- DSReg as the limitation of rotationally invariant distribution matching.

### 3. Method

- JEPA formulation.
- exact global, local, and dynamic terms.
- tensor shapes and sample/feature axes.
- random-projection sampling.
- computational complexity.

### 4. Experimental setup

- fixed data and splits;
- architecture and parameter count;
- training configuration and seeds;
- official frozen linear/kNN protocol;
- collapse diagnostics;
- compute environment.

### 5. Results

- baselines;
- main comparison;
- ablations;
- spectra and temporal diagnostics;
- compute cost.

### 6. Analysis and limitations

- explain successes and failures;
- acknowledge that rank/Gaussianity do not prove physical identifiability;
- discuss sensitivity and data-specific assumptions;
- note environmental cost and possible misuse/limitations honestly.

### 7. Statement of contributions

- identify each team member's concrete work;
- disclose how LLMs were used;
- state that the team verified every claim, citation, implementation, and result.

## 14. Reference set

Primary references to cite and verify in the final report:

1. Ermolov et al. *Whitening for Self-Supervised Representation Learning*. arXiv:2007.06346.
2. Zbontar et al. *Barlow Twins: Self-Supervised Learning via Redundancy Reduction*. arXiv:2103.03230.
3. Bardes et al. *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. arXiv:2105.04906.
4. Jing et al. *Understanding Dimensional Collapse in Contrastive Self-Supervised Learning*. arXiv:2110.09348.
5. Garrido et al. *RankMe*. arXiv:2210.02885.
6. Bardes et al. *VICRegL: Self-Supervised Learning of Local Visual Features*. arXiv:2210.01571.
7. Balestriero and LeCun. *LeJEPA*. arXiv:2511.08544.
8. Qu et al. *Representation Learning for Physical Simulations*. arXiv:2603.13227.
9. Zheng et al. *DSReg*. arXiv:2610.09457.
10. Karmann et al. *MotionJEPA*. arXiv:2609.23881. Treat this recent result as adjacent motivation, not established fact for active matter.

Before submission, verify author lists, titles, versions, and claims against the primary papers. Do not cite search summaries or make claims that exceed the experiments.

## 15. Definition of a successful assignment

The assignment is successful if it provides:

- a correct and fair reproduction of no-reg, VICReg, and SIGReg;
- a clearly defined and label-free criterion motivated by a diagnosed failure;
- a frozen-encoder evaluation accepted by the official scorer;
- multiple-seed and ablation evidence;
- collapse diagnostics that explain rather than merely decorate the result;
- honest failure and limitation analysis;
- a reproducible, preemption-safe pipeline; and
- a concise report whose claims are supported by tables, figures, code, and primary references.

Beating both baselines would be excellent, but the brief explicitly states that it is not required. A carefully demonstrated mechanism and a trustworthy negative or mixed result can earn a stronger scientific evaluation than an unexplained improvement from extensive tuning.
