# Final project video script

## 0:00–0:30 — Research question

Can a label-free JEPA learn active-matter embeddings that expose alpha and zeta
without collapsing spatial or dynamical information?

## 0:30–1:15 — Setup

- Show context and target windows, encoder, and predictor.
- State that physical labels never enter representation training.
- Explain frozen-encoder evaluation with the unchanged official scorer.

## 1:15–2:15 — Baselines and contribution

- Prediction-only, VICReg, legacy SIGReg, and corrected SIGReg.
- Hierarchical global, local, and dynamic anti-collapse views.
- Briefly connect the method to the new SVReg content-geometry framing.

## 2:15–3:00 — Fair protocol

- Same data, architecture, seed, updates, resolution, pooling, and scorer.
- Atomic checkpoints and Slurm requeue support.
- Short fixed-budget results are preliminary rather than full convergence.

## 3:00–4:15 — Metrics

- Insert verified validation results from [METRICS.md](METRICS.md).
- Show alpha and zeta separately and their mean MSE.
- Include one collapse diagnostic figure only if it clarifies the result.

## 4:15–5:00 — Interpretation

- State what improved and what did not.
- Discuss single-seed and short-budget uncertainty.
- End with the strongest evidence-backed conclusion, not a superiority claim.

## Recording checklist

- Replace every `TBD` with verified scorer output.
- Show no smoke-test loss as a scientific comparison.
- Do not reveal test metrics before freezing the selection rule.
- Put job, commit, and config identifiers in the report or backup slide.
