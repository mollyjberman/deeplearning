# Final project video outline

## 0:00–0:30 — Question

Can a label-free JEPA learn active-matter embeddings that expose alpha and zeta
without collapsing spatial or dynamical information?

## 0:30–1:15 — Setup

- Show context/target windows, encoder, and predictor.
- State explicitly that physical labels never enter representation training.
- Explain frozen-encoder evaluation with the unchanged official scorer.

## 1:15–2:15 — Baselines and contribution

- Prediction-only, VICReg, legacy SIGReg, corrected SIGReg.
- Hierarchical global, local, and dynamic anti-collapse views.
- One sentence on the new SVReg content–geometry framing.

## 2:15–3:00 — Fair protocol

- Same data, architecture, seed, updates, resolution, pooling, and scorer.
- Atomic checkpoints and Slurm requeue support.
- Short fixed-budget runs are preliminary, not full convergence.

## 3:00–4:15 — Metrics

- Insert the verified validation table.
- Show alpha and zeta separately, plus mean MSE.
- Add one collapse diagnostic figure if it clarifies the result.

## 4:15–5:00 — Interpretation

- State what improved and what did not.
- Discuss single-seed/short-budget uncertainty.
- End with the strongest evidence-backed conclusion, not a superiority claim.

## Recording checklist

- Replace all placeholders with scorer output.
- Include job/config/commit identifiers in backup slides or the report.
- Never show smoke-test losses as scientific comparisons.
- Do not reveal test metrics before the method-selection rule is frozen.
