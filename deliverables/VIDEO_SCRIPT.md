# Audit — four-minute final project video

Presenter: Molly Berman

Team: audit

Target: 3:45–3:55

## Central claim

Preventing collapse can expose substantially more physical information while
making the representation harder for the JEPA predictor to forecast. A useful
JEPA must preserve both informative variation and predictive alignment.

## Slide 1 — Question (0:00–0:25)

**Visual:** Active-matter sequence and: “Can a label-free JEPA recover the
governing physics without collapsing?”

**Say:**

“Can a model learn the physical state of an active fluid without seeing its
governing parameters? My result is that preventing collapse can dramatically
improve the physical information in a JEPA embedding, but it can also make that
embedding harder to predict. The model therefore has to preserve both useful
variation and predictive alignment.”

## Slide 2 — Evaluation contract (0:25–0:55)

**Visual:** Insert `figures/presentation/evaluation_contract.svg`.

**Say:**

“The model receives four-frame context and target windows from the fixed
active-matter dataset. Alpha and zeta never enter representation training. I
train from scratch, freeze the encoder, globally pool its latent sites, and use
the unchanged course scorer for linear and nearest-neighbor regression. Lower
MSE is better. I reserve the test split for one final evaluation and use
validation only for development and selection.”

## Slide 3 — The collapse problem (0:55–1:20)

**Visual:** Insert `figures/presentation/collapse_baselines.svg`. Frame
prediction-only as the failure mode, not an anti-collapse method. Put the
legacy/corrected SIGReg implementation note in a small footer rather than a
fourth column.

**Say:**

“Prediction alone admits a constant solution. VICReg counters it with
feature-wise variance and covariance constraints. Hierarchical SIGReg instead
matches distributions at several spatial and temporal scales. I also preserve
the supplied SIGReg as a legacy control and correct its projection lifecycle.
These are baselines, not my contribution. Their audit shows that prediction,
probe quality, and spectral non-collapse can disagree.”

## Slide 4 — Proposed objective (1:20–1:55)

**Visual:** Insert `figures/presentation/multiscale_objective.svg` and reveal
its three lower overlays sequentially. The context and target use the same
shared encoder; this model does not use an EMA target encoder.

\[
L=2L_{\mathrm{pred}}+L_{\mathrm{global}}+L_{\mathrm{local}}
+L_{\mathrm{dynamic}}+L_{\mathrm{site}}.
\]

**Say:**

“My method constrains collapse at several scales. Prediction still matches the
full predicted and target tensors. A global term acts on pooled vectors, local
and dynamic terms preserve spatial and transition variation, and Site-VICReg
applies variance and covariance regularization to sampled prediction and
target sites. Every term is label-free. The variance and covariance formulas
come from VICReg; my contribution is applying them to sampled spatiotemporal
sites and composing them with the multiscale JEPA objective.”

## Slide 5 — Result and measured tradeoff (1:55–3:05)

**Visual:** Insert `figures/presentation/confirmed_result.svg`. Reveal the
linear panel, kNN panel, geometry, three-model clean prediction comparison,
and frozen-encoder calibration in that order.

**Say:**

“I confirmed hierarchical SIGReg, VICReg, and Site-VICReg for 5,000 updates on
seeds 42, 43, and 44. Site-VICReg gives the strongest frozen representation
among the evaluated methods.
Its linear mean MSE is 0.233, compared with 0.371 for VICReg, and its nearest-
neighbor MSE is 0.251, compared with 0.386. It raises effective rank from 15.4
to 47.3 and lowers the condition number from about 854 to 174.
Equal-weighting 24 validation trajectories preserves both advantages over
VICReg; hierarchical SIGReg remains tied on linear recovery but worse on kNN.

“But this is not an unqualified win. A clean normalized audit shows that
hierarchical SIGReg is the strongest latent predictor, followed by VICReg.
Site-VICReg still beats persistence, with full-latent prediction skill 0.51,
but its broader representation is harder to forecast. Freezing that encoder
and calibrating only the predictor raises clean skill to 0.79 while preserving
the encoder bit-for-bit. This supports an optimization-tradeoff explanation;
it does not prove one.”

## Slide 6 — Conclusion (3:05–3:45)

**Visual:** Three large lines: strongest frozen representation; non-collapse is
not predictive alignment; predictor calibration recovers much of the gap.
Place “three seeds; repeated validation selection” in a small limitations
footer. Show “held-out test: linear 0.2422; kNN 0.2990.”

**Say:**

“Among the evaluated methods, Site-VICReg gives the strongest overall frozen
representation: it improves linear recovery relative to VICReg, neighborhood
regression, and embedding geometry while retaining positive clean prediction
skill. Predictor-only calibration recovers much of
the prediction gap without changing the encoder. The evidence is limited to
three seeds and repeated validation selection; a post-hoc 24-trajectory check
reduces but does not eliminate dependence concerns, and zeta remains harder
than alpha. The lesson is that preventing collapse is not enough: a useful JEPA
representation must preserve physically meaningful variation while remaining
predictable.”

## Final receipt insertion

> “I selected Site-VICReg seed 44 using validation only. Its single held-out
> test evaluation produced linear MSE 0.2422 and kNN MSE 0.2990.”

If adding this sentence would exceed four minutes, show the receipt visually
in the footer without reading it aloud.

## Recording checklist

- [x] Final clean audits and calibration are incorporated with verified numbers.
- [x] Post-hoc trajectory sensitivity is incorporated with its interpretation limits.
- [x] Final method, seed, artifact hash, and receipt match `audit.npz`.
- [ ] No training loss is substituted for official probe MSE.
- [ ] Every plot says validation or test and labels lower MSE as better.
- [ ] No smoke result is presented as scientific evidence.
- [ ] Slides use at least 28-point text and avoid terminals or source code.
- [ ] Slides use one visual concept at a time and do not require reading while
      listening.
- [ ] Opening and final sentence are memorized; delivery is slow and audible.
- [ ] Final recording is audible, legible, and no longer than four minutes.
