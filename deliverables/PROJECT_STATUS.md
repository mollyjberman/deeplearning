# Project status and assignment compliance

## Executive summary

This project trains a Joint-Embedding Predictive Architecture (JEPA) on the
official `active_matter` dataset and studies whether label-free anti-collapse
criteria preserve physically useful information. The encoder never receives
the physical parameters alpha or zeta during representation training. After
training, the encoder is frozen, one embedding is exported for each required
sample, and the unchanged course `score.py` measures how well linear and kNN
regressors recover alpha and zeta.

The proposed method is **hierarchical anti-collapse regularization**. It
combines three views of the latent representation:

1. a global term over pooled simulation-window embeddings;
2. a local term over sampled spatial latent sites; and
3. a dynamic term over context-to-target latent changes.

The complete matched 160-update screen is working. Hierarchical SIGReg gives
the best validation linear mean MSE, **0.2283**, compared with **0.3063** for
VICReg, the strongest required baseline by that metric. VICReg, however, gives
better kNN MSE and healthier pooled geometry. This is the central scientific
finding so far: **physical-parameter accessibility and global dimensional
non-collapse are related but are not the same property**.

The final method is not frozen yet. Six longer confirmation runs compare
hierarchical SIGReg and VICReg at seeds 42, 43, and 44. Their initial jobs were
configured for one epoch, which contains 1,618 batches, rather than the intended
5,000 global updates. Those 1,618 updates are valid. A tested continuation
workflow now resumes their full checkpoints and stops each run at exactly
global step 5,000. No held-out test score has been requested.

## 1. Assignment objective

The assignment requires a JEPA trained from scratch to learn useful active-
matter representations without alpha or zeta supervision. A successful project
must compare meaningful anti-collapse criteria, freeze the encoder for
evaluation, use the official scorer, analyze collapse separately from probe
accuracy, and produce a reproducible final artifact.

The project asks:

> Can an anti-collapse criterion that protects global, local, and transition
> variation make active-matter JEPA embeddings more physically informative than
> prediction-only training, VICReg, and SIGReg?

This question directly addresses the assignment rather than treating the
leaderboard score as the only measure of representation quality.

## 2. What has been implemented and verified

### 2.1 Common JEPA pipeline

The working pipeline contains:

- a shared convolutional encoder for context and target windows;
- a convolutional predictor that maps context latents toward target latents;
- latent prediction MSE;
- selectable, explicitly named anti-collapse objectives;
- deterministic frozen-encoder embedding extraction;
- validation scoring with the protected official `score.py`;
- label-free collapse diagnostics;
- atomic, full-state checkpoints and Slurm requeue support; and
- dependency-driven training, extraction, scoring, and diagnostics jobs.

The core encoder has **2,056,304** parameters and the predictor has **801,664**
parameters, for **2,857,968 total model parameters**. This is far below the
100-million-parameter assignment limit.

### 2.2 Required and audited baselines

Five matched methods have completed training, extraction, validation scoring,
and pooled-embedding diagnostics:

1. **Prediction only.** Establishes whether latent prediction admits collapse
   without an explicit anti-collapse criterion.
2. **VICReg.** Uses invariance, coordinate-variance, and covariance penalties.
3. **Legacy SIGReg.** Preserves the supplied implementation as a named control.
4. **Corrected SIGReg.** Corrects projection-state persistence and sample/
   feature-axis semantics without silently rewriting the legacy baseline.
5. **Hierarchical SIGReg.** The proposed global/local/dynamic criterion.

The supplied SIGReg path was audited before correction. The legacy version
flattened an entire latent video into one feature vector and recreated its
projection object on every loss call. The corrected implementation instead
treats latent sites as observations, channels as features, advances its random
projection sequence, and checkpoints that state. Keeping both versions makes
the comparison transparent.

### 2.3 Tests and numerical safeguards

The repository includes tests for:

- explicit loss selection and configuration validation;
- frozen-reference VICReg behavior;
- legacy versus corrected SIGReg behavior;
- constant, Gaussian, low-rank, and redundant representations;
- finite losses and gradients;
- deterministic random sampling and checkpoint round-trips;
- global, local, and dynamic hierarchical terms;
- research variants and extraction/scoring orchestration;
- model parameter limits and configuration-to-model wiring;
- seed-safe artifact naming; and
- exact global confirmation-step budgeting.

The official scorer is treated as protected and was not modified. Extraction
checks finite arrays, sample IDs, compatible checkpoints, and output shape
before writing an artifact.

### 2.4 Reliability work

Training jobs use the course Slurm account and the allowed A100 partition.
Full checkpoints preserve the encoder, predictor, optimizer, scheduler, loss-
module state, counters, configuration, source metadata, and random states.
Jobs request `--requeue`, and checkpoints are written atomically. Multiple
requeue smoke tests exercised checkpoint creation and restart behavior; the
remaining reliability caveat is documented rather than hidden.

## 3. Completed matched validation results

All values below come from the unchanged official scorer in validation mode.
Lower MSE is better. These runs used seed 42, 224 x 224 inputs, the same
architecture, the same pooling rule, and 160 training updates. Because the
entire 160-update schedule was warmup, these are controlled screens rather than
claims of convergence.

| Method | Linear alpha | Linear zeta | Linear mean | kNN mean |
|---|---:|---:|---:|---:|
| Prediction only | 0.1440 | 0.5194 | 0.3317 | 0.4559 |
| VICReg | 0.1371 | 0.4756 | 0.3063 | **0.3314** |
| Legacy SIGReg | 0.1335 | 0.4848 | 0.3091 | 0.4591 |
| Corrected SIGReg | 0.1341 | 0.5074 | 0.3207 | 0.4620 |
| Hierarchical SIGReg | **0.0704** | **0.3861** | **0.2283** | 0.5063 |

Hierarchical SIGReg improves linear mean MSE by approximately **25.5%** relative
to VICReg. Its kNN score is worse, so it is not accurate to claim that it is
uniformly superior.

## 4. What the collapse diagnostics show

Probe MSE measures access to alpha and zeta; it does not by itself prove that
the embedding is noncollapsed. The project therefore reports label-free pooled
geometry separately.

| Method | RankMe | Participation ratio | Mean coordinate std | Off-diagonal covariance ratio |
|---|---:|---:|---:|---:|
| Prediction only | 1.176 | 2.604 | 0.00011 | 0.982 |
| VICReg | **11.491** | **3.194** | **0.15157** | **0.977** |
| Legacy SIGReg | 1.262 | 2.639 | 0.00015 | 0.983 |
| Corrected SIGReg | 1.213 | 2.556 | 0.00012 | 0.982 |
| Hierarchical SIGReg | 4.920 | 1.032 | 0.06920 | 0.995 |

VICReg has the healthiest pooled global geometry. Hierarchical SIGReg increases
scale and RankMe relative to prediction-only and SIGReg, but its centered
variation remains dominated by very few directions. The evidence therefore
supports a nuanced conclusion:

> Hierarchical transition-aware regularization makes the governing parameters
> more linearly accessible in the short screen, while VICReg better preserves
> broad pooled geometry and neighborhood performance.

These diagnostics operate on globally pooled embeddings. They cannot, by
themselves, establish whether every unpooled local or transition feature is
healthy.

## 5. Completed exploratory experiments

### 5.1 Research variants

Five additional label-free variants completed matched 160-update validation
screens:

| Variant | Linear mean | kNN mean | RankMe | Participation ratio | Interpretation |
|---|---:|---:|---:|---:|---|
| Slow-fast 0.1 | 0.2348 | 0.4629 | 1.980 | 1.040 | Nearly matches hierarchical linear MSE, but remains spectrally concentrated. |
| Slow-fast 1.0 | 0.2586 | 0.5341 | 2.791 | 1.027 | Stronger slowness does not improve the main probe. |
| Flow-aligned | 0.4394 | 0.5599 | 1.949 | 1.688 | The uncalibrated flow pilot performs poorly. |
| Innovation noisy | 0.2556 | 0.4858 | 8.419 | 2.143 | Best centered geometry among these variants, but weaker probe MSE than hierarchical. |
| Innovation clean | 0.2778 | 0.4305 | 8.906 | 1.297 | Removing augmentation noise changes the tradeoff but does not win the primary metric. |

These experiments investigate persistent versus fast channels, physically
transported local features, and explicit difference-field innovations. They
are exploratory and do not replace the required baseline comparison.

### 5.2 Geometry and component ablations

Five matched geometry ablations completed:

| Ablation | Linear mean | kNN mean | RankMe | Participation ratio |
|---|---:|---:|---:|---:|
| Hierarchical global + dynamic | 0.2542 | 0.5187 | 3.961 | 1.024 |
| Hierarchical global + local | 0.3222 | 0.4608 | 1.187 | 2.533 |
| Hierarchical global only | 0.3214 | 0.4633 | 1.220 | 2.569 |
| Hybrid 1/1/1 | 0.2856 | 0.4107 | 5.882 | 1.254 |
| Hybrid global-5 | 0.2558 | 0.4082 | 3.253 | 1.328 |

The main inference is that the dynamic term accounts for most of the
hierarchical linear-probe improvement. Global-only and global-plus-local remain
close to low-information solutions. Hybrid objectives improve some geometric
statistics and kNN performance but do not recover VICReg-like geometry.

### 5.3 Supplementary binary ablations

- Dynamic-only training completed; its extraction was still pending during the
  latest recorded status.
- Local-only training was cancelled during repeated Burst provisioning and was
  not rerun.
- Local-plus-dynamic training was cancelled during repeated Burst provisioning
  and was not rerun.

The two missing conditions are planned but unobserved. They are not negative
results, and no conclusion is drawn from their absence.

## 6. Confirmation runs currently in progress

The short screen selected hierarchical SIGReg and VICReg for confirmation.
Each method is being evaluated at seeds 42, 43, and 44 with a target of 5,000
global updates and 100 explicit warmup updates.

The first launcher used `num_epochs=1` with `steps=5000`. In this training loop,
`steps` was a per-epoch cap, and the finite loader contained 1,618 batches.
Consequently, a job completed one valid epoch at global step 1,618. This was a
schedule bug, not missing data, corrupted samples, or invalid optimization.

The repair:

- retains the completed 1,618 updates and full checkpoints;
- adds a distinct positive `train.max_steps` global budget;
- uses up to four dataset epochs;
- resumes optimizer, scheduler, model, loss, and RNG state; and
- stops at exactly global step 5,000.

The original encoder, predictor, losses, data, and evaluation logic are
unchanged by this repair. Old per-epoch `train.steps` behavior is preserved for
prior experiments. Confirmation evaluation will be resubmitted against the
continued 5,000-step checkpoints.

## 7. Assignment-requirement matrix

| Requirement | How this project satisfies it | Status |
|---|---|---|
| Use the supplied `active_matter` data and fixed splits | Training and extraction use the official dataset and split contract. | Satisfied |
| Train from random initialization | Baselines and proposed method use no pretrained encoder or predictor. | Satisfied |
| Do not use alpha or zeta during representation learning | `train.include_labels=false`; labels are attached only to frozen exported embeddings for scoring. | Satisfied |
| Remain a JEPA | The predictor maps context embeddings toward target embeddings using latent MSE. | Satisfied |
| Fewer than 100M parameters | Encoder + predictor total 2,857,968 parameters. | Satisfied |
| Include prediction-only, VICReg, and SIGReg | All required controls plus legacy/corrected SIGReg and hierarchical SIGReg completed. | Satisfied |
| Fair controlled comparison | Same architecture, seed, resolution, updates, pooling, and scorer in the matched screen. | Satisfied for pilot; multi-seed confirmation in progress |
| Freeze the backbone for evaluation | Extraction runs the trained encoder without representation updates; probes are downstream only. | Satisfied |
| Evaluate alpha and zeta with linear and kNN MSE | The unchanged official scorer reports both parameters and both probe families. | Satisfied on validation |
| Use validation for selection | All reported selection results are validation-only. | Satisfied |
| Reserve held-out test until method freeze | No `--test` result has been requested. | Satisfied; final action pending |
| Export one valid embedding per required ID, dimension <=1024 | Extraction validates IDs, finiteness, checkpoint compatibility, and dimensional limits. | Satisfied for evaluated artifacts; final `audit.npz` pending |
| Analyze collapse, not only leaderboard MSE | RankMe, participation ratio, variance, and covariance redundancy are reported separately. | Satisfied |
| Checkpoint and tolerate preemption | Atomic full-state checkpoints, Slurm requeue flags, restart state, and logs are implemented. | Implemented; reliability caveat documented |
| Reproducible code and environment | Git history, configs, manifests, `ENV.md`, requirements, pip freeze, logs, job IDs, and seed records are maintained. | Substantially satisfied; final hashes/accounting pending |
| Four-minute video | A timed script and presentation plan exist. | Draft complete; final metrics and recording pending |
| Submit team embedding and receipt | Solo team name is `audit`; final file will be `audit.npz` and scored once with `--test`. | Pending method freeze |
| Final report and code deliverables | Report, metrics, reproducibility record, figures, and checklist exist. | Drafted; final confirmation evidence pending |

## 8. What remains before submission

### Before selecting the final model

1. Finish all six 5,000-step confirmation runs.
2. Extract six unique, seed-specific validation artifacts.
3. Run the official scorer in validation mode.
4. Compute the same label-free diagnostics for all six artifacts.
5. Compare mean, spread, failures, and geometry across seeds.
6. Apply the frozen rule: lowest validation linear mean MSE; exact ties are
   broken by kNN mean and then the stronger label-free diagnostic.

### After selecting the final model

1. Freeze the method, checkpoint, pooling, and artifact format.
2. Extract the final encoder embeddings as `audit.npz`.
3. Validate shape, IDs, finiteness, dimension, and SHA-256 hash.
4. Run the protected scorer on the held-out test exactly once:

   ```bash
   python score.py --test audit.npz
   ```

5. Preserve the printed receipt verbatim.
6. Replace every final placeholder in the video, report, metrics, and
   reproducibility record.
7. Submit the four-minute video, `audit.npz`, and the receipt to the correct
   Brightspace assignment. Do not include the later report in that upload.

### Final reproducibility tasks

- Record checkpoint and artifact hashes.
- Record final job runtimes, restart counts, GPU model, peak memory, and total
  GPU allocation.
- Archive the resolved configuration and exact source commit.
- Verify that report, video, metrics table, scorer output, and receipt agree.

## 9. Claims currently supported by evidence

The project can presently claim:

- The label-free hierarchical criterion substantially improves short-budget
  validation linear access to alpha and zeta relative to the required
  baselines.
- VICReg preserves healthier pooled representation geometry and much better
  kNN performance than hierarchical SIGReg in the same screen.
- The dynamic component is the main observed source of the hierarchical linear
  improvement.
- A representation may expose governing parameters linearly while remaining
  highly anisotropic or low-dimensional after centering.
- Independent augmentation noise is a confound in raw transition differences;
  noisy/clean innovation experiments demonstrate that this factor matters.

The project cannot yet claim:

- that hierarchical SIGReg wins across seeds or after longer training;
- that it is globally noncollapsed in every meaningful sense;
- that the dynamic term isolates physical motion rather than a mixture of
  physical change and augmentation noise;
- that missing local-only or local-plus-dynamic ablations failed; or
- any held-out test performance.

Those boundaries make the current work more credible: successful results,
tradeoffs, missing evidence, and active confirmation are all stated explicitly.

## 10. Where the evidence lives

- `deliverables/METRICS.md`: verified validation tables and selection rule.
- `deliverables/FINAL_REPORT.md`: active report draft.
- `deliverables/VIDEO_SCRIPT.md`: four-minute presentation script.
- `deliverables/REPRODUCIBILITY.md`: compute, provenance, artifacts, and LLM-use record.
- `deliverables/RESEARCH_VARIANTS.md`: implemented exploratory variants and incomplete supplementary runs.
- `RESEARCH_ROADMAP.md`: additional architecture and objective ideas not yet evaluated.
- `docs/reference/BASELINE_MANIFEST.md`: frozen baseline and scorer audit.
- `docs/reference/MATH_AUDIT.md`: mathematical definitions and tensor semantics.
- `docs/planning/IMPLEMENTATION_PLAN.md`: implementation and evaluation protocol.
- `/scratch/mjb9467/fall26`: runtime manifests, checkpoints, artifacts, logs, diagnostics, and environment captures.

## 11. Contribution and tool-use disclosure

Molly Berman is the sole project member. She selected the research question,
made experimental decisions, ran and monitored the NYU Burst jobs, inspected
the outputs, and is responsible for every final claim.

OpenAI Codex assisted with code review, debugging, tests, orchestration,
documentation, and analysis organization. Molly reviewed the changes and
verified numerical statements against saved outputs. No LLM-generated content
or synthetic data was used as representation-training data.
