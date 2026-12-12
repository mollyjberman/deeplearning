# Documentation guide

Documents are grouped by whether they are active, authoritative references, or
historical planning material.

## Active documents

- [`../deliverables/`](../deliverables/README.md): report, video, metrics,
  reproducibility record, and submission checklist.
- [`../RESEARCH_ROADMAP.md`](../RESEARCH_ROADMAP.md): prioritized experiments
  to consider after fixed-architecture confirmation.
- [`../ENV.md`](../ENV.md): required environment and execution record.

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

- [`archive/FINAL_REPORT_DRAFT.md`](archive/FINAL_REPORT_DRAFT.md): superseded
  report draft.
- [`archive/VIDEO_OUTLINE.md`](archive/VIDEO_OUTLINE.md): superseded five-minute
  outline. The active four-minute script is in `deliverables/VIDEO_SCRIPT.md`.

Do not copy runtime logs or binary artifacts into this directory. Preserve them
under `/scratch/mjb9467/fall26` and record only small, reviewable evidence in
Git.
