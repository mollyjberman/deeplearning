# Documentation guide

Documents are grouped by whether they are active, authoritative references, or
historical planning material.

## Active documents

- [`../deliverables/`](../deliverables/README.md): report, video, metrics,
  reproducibility record, and submission checklist.
- [`../ENV.md`](../ENV.md): required environment and execution record.
- [`../deliverables/ARCHITECTURE_EXPERIMENTS.md`](../deliverables/ARCHITECTURE_EXPERIMENTS.md):
  current gated follow-up experiments and promotion rules.
- [`../deliverables/TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md`](../deliverables/TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md):
  completed 24-cluster post-hoc sensitivity result and interpretation limits.

## Reference

- [`reference/BASELINE_MANIFEST.md`](reference/BASELINE_MANIFEST.md): frozen
  upstream behavior, scorer fingerprint, and assignment invariants.
- [`reference/MATH_AUDIT.md`](reference/MATH_AUDIT.md): mathematical
  conventions implemented by the losses and diagnostics.
- [`reference/NYU_PIPELINE.md`](reference/NYU_PIPELINE.md): local-to-Burst
  operational workflow.

## Planning history

- [`planning/BEST_POSSIBLE_ASSIGNMENT_PLAN.md`](planning/BEST_POSSIBLE_ASSIGNMENT_PLAN.md):
  original scientific plan.
- [`planning/IMPLEMENTATION_PLAN.md`](planning/IMPLEMENTATION_PLAN.md): ordered
  engineering checklist. It is retained as provenance; current status belongs
  in the deliverables and runtime manifests.

## Archive

See [`archive/README.md`](archive/README.md) for the archive contract and full
inventory.

- [`archive/FINAL_REPORT_DRAFT.md`](archive/FINAL_REPORT_DRAFT.md): superseded
  report draft.
- [`archive/VIDEO_OUTLINE.md`](archive/VIDEO_OUTLINE.md): superseded five-minute
  outline. The active four-minute script is in `deliverables/VIDEO_SCRIPT.md`.
- [`archive/RESEARCH_ROADMAP.md`](archive/RESEARCH_ROADMAP.md): original
  post-confirmation roadmap; several proposed pilots were subsequently run.
- [`archive/RESEARCH_VARIANTS.md`](archive/RESEARCH_VARIANTS.md): historical
  exploratory-variant plan and early results, superseded by `METRICS.md`.
- `archive/*-snapshot.pdf`: generated snapshots retained for provenance. Their
  Markdown sources in `deliverables/` are authoritative and must be regenerated
  before distribution.

Do not copy runtime logs or binary artifacts into this directory. Preserve them
under `/scratch/mjb9467/fall26` and record only small, reviewable evidence in
Git.
