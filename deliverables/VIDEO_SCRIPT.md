# Audit — four-minute final project video

Presenter: Molly Berman

Team: audit

Target: 3:45–3:55

## Central claim

Preventing collapse and learning an accurate predictive JEPA are related but
different objectives; the best model must preserve representation quality and
prediction fidelity.

## Slide 1 — Question (0:00–0:25)

**Visual:** Active-matter sequence and: “Can a label-free JEPA recover the
governing physics without collapsing?”

**Say:**

“Can a model learn the physical state of an active fluid without seeing its
governing parameters? I train a joint-embedding predictive architecture, or
JEPA, to predict future representations from past observations. I ask whether
the frozen embedding exposes alpha and zeta while preserving useful variation
globally, locally, and across transitions.”

## Slide 2 — Evaluation contract (0:25–0:55)

**Visual:** Four context frames → encoder → predictor → target embedding. Put
alpha and zeta after a large “freeze encoder” divider.

**Say:**

“The model receives four-frame context and target windows from the fixed
active-matter dataset. Alpha and zeta never enter representation training. I
train from scratch, freeze the encoder, globally pool its latent sites, and use
the unchanged course scorer for linear and nearest-neighbor regression. Lower
MSE is better. I reserve the test split for one final evaluation and use
validation only for development and selection.”

## Slide 3 — Baselines and failure modes (0:55–1:25)

**Visual:** Prediction-only, VICReg, supplied SIGReg, corrected SIGReg. Under
each, show the collapse mechanism or constraint in one phrase.

**Say:**

“Prediction alone admits a constant solution. VICReg counters collapse with
variance and covariance constraints. I preserve the supplied SIGReg as a
legacy control and evaluate a corrected version that treats latent sites as
samples and advances checkpointed projection directions. These are required
baselines, not my contribution. Their audit showed that probe quality,
neighborhood quality, and spectral non-collapse can disagree.”

## Slide 4 — Proposed objective (1:25–2:05)

**Visual:** Show the equation and five small tensor diagrams.

\[
L=2L_{\mathrm{pred}}+L_{\mathrm{global}}+L_{\mathrm{local}}
+L_{\mathrm{dynamic}}+L_{\mathrm{site}}.
\]

**Say:**

“My method constrains collapse at several scales. Prediction matches the full
predicted and target tensors. Global SIGReg acts on pooled vectors, local
SIGReg acts on 256 sampled sites, and the dynamic term floors variance in
context-to-target transitions. Site-VICReg adds variance and covariance
regularization to prediction and target sites. Every term is label-free.”

## Slide 5 — Three-seed confirmation (2:05–3:05)

**Visual:** Use `confirmed_tradeoff.png`, followed briefly by
`confirmed_geometry.png`. State “validation, 5,000 updates, seeds 42–44.”

**Say:**

“I confirmed hierarchical SIGReg, VICReg, and Site-VICReg for 5,000 updates on
seeds 42, 43, and 44. Site-VICReg gives the strongest frozen representation.
Its linear mean MSE is 0.233, compared with 0.371 for VICReg, and its nearest-
neighbor MSE is 0.251, compared with 0.386. It also increases effective rank
from 15.4 for VICReg and 2.9 for hierarchical SIGReg to 47.3, while reducing
the condition number to about 174.

“But this is not an unqualified win. On independently noise-augmented
validation windows, hierarchical SIGReg has raw latent prediction MSE 0.022,
VICReg has 0.092, and Site-VICReg has 0.958. These raw values are confounded by
unpredictable target noise and objective-dependent latent scale, so they do not
by themselves establish poor clean predictive fidelity. Increasing the
prediction weight lowered this raw error in short pilots but gave back the
probe gains. I therefore audit clean, normalized prediction separately.”

## Slide 6 — Conclusion and limitations (3:05–3:50)

**Visual:** Three lines: strongest representation, unresolved tradeoff, honest
limitations. Add the final receipt only after the method is frozen.

**Say:**

“The main result is that Site-VICReg improves linear recovery, neighborhood
regression, and global embedding geometry. Its higher raw noisy-validation
prediction loss exposes a possible tradeoff that requires a clean,
scale-normalized audit. This separates two notions that training loss alone
can hide: non-collapse and predictive fidelity.

“The evidence uses only three seeds, and repeated validation experiments create
selection bias. Sites from the same trajectory are correlated, and zeta
remains harder than alpha. Dual-head and trajectory-code pilots did not pass
their controls. I keep negative and pending experiments separate from confirmed
results. The broader lesson is that anti-collapse must preserve the right
information without replacing the predictive task it should support.”

## Final receipt insertion — only after freezing

Do not record this sentence until the final validation candidate is frozen and
the protected scorer has been invoked once:

> “I selected **FINAL METHOD AND SEED** using validation only. Its single
> held-out test evaluation produced **EXACT RECEIPT/METRIC**.”

If adding this sentence would exceed four minutes, show the receipt visually
in the footer without reading it aloud.

## Recording checklist

- [ ] Pending experiments are incorporated with verified numbers or omitted.
- [ ] Final method, seed, artifact hash, and receipt match `audit.npz`.
- [ ] No training loss is substituted for official probe MSE.
- [ ] Every plot says validation or test and labels lower MSE as better.
- [ ] No smoke result is presented as scientific evidence.
- [ ] Slides use at least 28-point text and avoid terminals or source code.
- [ ] Final recording is audible, legible, and no longer than four minutes.
