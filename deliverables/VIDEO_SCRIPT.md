# Audit — four-minute final project video script

- Presenter: Molly Berman
- Team: audit

## 0:00–0:25 — Research question

Can a label-free JEPA learn active-matter embeddings that expose alpha and zeta
without collapsing spatial or dynamical information?

## 0:25–1:00 — Setup

- Show context and target windows, encoder, and predictor.
- State that physical labels never enter representation training.
- Explain frozen-encoder evaluation with the unchanged official scorer.

## 1:00–1:50 — Baselines and contribution

- Prediction-only, VICReg, legacy SIGReg, and corrected SIGReg.
- Hierarchical global, local, and dynamic anti-collapse views.
- Briefly connect the method to the new SVReg content-geometry framing.

## 1:50–2:25 — Fair protocol

- Same data, architecture, seed, updates, resolution, pooling, and scorer.
- Atomic checkpoints and Slurm requeue support.
- Short fixed-budget results are preliminary rather than full convergence.

## 2:25–3:25 — Metrics and collapse analysis

- Insert verified validation results from [METRICS.md](METRICS.md).
- Show alpha and zeta separately and their mean MSE.
- Contrast official alpha/zeta information metrics with one label-free collapse
  diagnostic; explain that the leaderboard score does not itself measure collapse.

## 3:25–4:00 — Interpretation

- State what improved and what did not.
- Discuss single-seed and short-budget uncertainty.
- End with the strongest evidence-backed conclusion, not a superiority claim.

## Recording checklist

- Replace every `TBD` with verified scorer output.
- Show no smoke-test loss as a scientific comparison.
- Do not reveal test metrics before freezing the selection rule.
- Put job, commit, and config identifiers in the report or backup slide.
- Keep the final recording at or below four minutes.
