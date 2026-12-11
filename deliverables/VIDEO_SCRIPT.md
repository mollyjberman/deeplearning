# Audit — four-minute final project video

Presenter: Molly Berman

Team: audit

Target length: 3:45–3:55, leaving a small submission margin

## Central claim

Avoiding collapse globally does not guarantee preservation of local structure or physical dynamics.

## Slide 1 — Question (0:00–0:25)

**Visual:** One active-matter sequence, the title, and the central claim.

**Say:**

“Can a model learn the physical state of an active fluid without ever seeing its governing parameters? I train a joint-embedding predictive architecture, or JEPA, to predict future representations from past observations. My question is not only whether the embedding exposes alpha and zeta, but whether it does so without losing information globally, locally, or across time.”

## Slide 2 — Task and evaluation contract (0:25–0:55)

**Visual:** Four-frame context → encoder and predictor → target embedding; alpha and zeta appear only after a large “freeze encoder” divider.

**Say:**

“The model receives four-frame context and target windows from active-matter simulations. Alpha and zeta never enter training. After training, I freeze the encoder, globally pool its latent sites, and use the course scorer to fit linear and nearest-neighbor probes. This tests how accessible the physical parameters are. Importantly, probe MSE alone does not prove that the representation has avoided collapse, so I analyze representation statistics separately.”

## Slide 3 — Baseline audit (0:55–1:30)

**Visual:** Four columns: prediction-only, VICReg, legacy SIGReg, corrected SIGReg. Under legacy SIGReg, highlight “flattening” and “recreated projections.”

**Say:**

“I first audited four baselines. Prediction alone admits uninformative solutions. VICReg treats sampled sites as observations and channels as features. In the supplied SIGReg implementation, the whole video was flattened, and its projection module was recreated on every call, repeating rather than advancing projection directions. I preserve that behavior as a legacy control, and compare it with a corrected implementation whose projection sequence persists and advances. This repair is a baseline correction, not my scientific contribution.”

## Slide 4 — Hierarchical hypothesis (1:30–2:10)

**Visual:** The objective, with three small diagrams labeled global, local, and dynamic.

\[
L=L_{pred}+\lambda_G R_G+\lambda_L R_L+\lambda_D R_D
\]

**Say:**

“My hypothesis is that collapse must be constrained at the scales where useful physics lives. The global term regularizes pooled video representations, matching the vector submitted to the scorer. The local term regularizes sampled spatial sites so global averaging cannot hide spatial collapse. The dynamic term acts on context-to-target latent changes so a representation cannot remain diverse yet ignore motion. All three are label-free. They encourage informative geometry, but they do not by themselves prove physical understanding.”

## Slide 5 — Controlled comparison and results (2:10–3:05)

**Visual:** A compact validation table for the five methods, followed by one plot of the most informative collapse diagnostic. Highlight only the selected row.

**Say:**

“I compare prediction-only, VICReg, legacy SIGReg, corrected SIGReg, and the hierarchical objective using the same architecture, seed, 224-by-224 inputs, 160 updates, pooling rule, and official scorer. These are matched short-budget runs, not claims of convergence. On validation, **[FINAL_METHOD]** achieved a linear mean MSE of **[VAL_LINEAR_MEAN]**, compared with **[BEST_BASELINE_VAL]** for the best baseline, and a k-nearest-neighbor mean MSE of **[VAL_KNN]**. Its **[DIAGNOSTIC_NAME]** was **[DIAGNOSTIC_RESULT]**. Thus the probe and collapse diagnostics **[AGREED_OR_DISAGREED]**. That distinction matters: parameter accessibility and non-collapse are related, but they are not the same claim.”

## Slide 6 — Conclusion and limitations (3:05–3:50)

**Visual:** Three lines only: result, limitation, takeaway. Put the final held-out test receipt in a small footer.

**Say:**

“The main result is **[ONE_SENTENCE_EVIDENCE_BACKED_RESULT]**. A further validation-only experiment, **[RESEARCH_VARIANT_OR_OMIT]**, tests whether slow and fast channels, flow-aligned features, or explicit innovations better preserve dynamics; I include it only if it completes under the same evaluation contract. The present evidence is limited by one seed, a short training budget, noisy temporal differences, and an uncalibrated flow approximation. I selected the submission using validation results only, then evaluated the held-out test once. The submitted embedding received a test mean MSE of **[TEST_MEAN]**. The broader lesson is that anti-collapse is not merely making embeddings nonconstant. It is preserving the right information at the scales where the physics lives.”

## Recording rules

- Use at most six slides, at least 28-point text, and one conclusion per slide.
- Do not show terminals, source code, or dense tables.
- Label every axis and state that lower MSE is better.
- Show validation evidence before the single held-out test receipt.
- Omit any research variant that is incomplete or lacks a matched evaluation.
- Rehearse at 125–135 words per minute; aim for 3:50, never over 4:00.
- Leave about five seconds of silence before and after speaking.

## Final replacement checklist

- [ ] Replace every bracketed field from saved scorer and diagnostic outputs.
- [ ] Confirm the selected method matches the encoder used for `audit.npz`.
- [ ] Never substitute training loss for official probe MSE.
- [ ] Do not report a smoke-test result as scientific evidence.
- [ ] Verify the final file is audible, legible, and no longer than four minutes.
