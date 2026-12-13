# Final project deliverables

All human-facing deliverables are maintained as Markdown until final export.

- [PROJECT_STATUS.md](PROJECT_STATUS.md): consolidated record of completed work,
  current experiments, supported claims, and assignment compliance.
- [MODEL_SUMMARY.md](MODEL_SUMMARY.md): concise description of the selected
  model, baseline comparison, advantages, disadvantages, and assignment
  compliance.

- [FINAL_REPORT.md](FINAL_REPORT.md): report draft and verified-results table.
- [VIDEO_SCRIPT.md](VIDEO_SCRIPT.md): timed presentation outline and script.
- [PRESENTATION_PLAN.md](PRESENTATION_PLAN.md): six-slide build and recording checklist.
- [METRICS.md](METRICS.md): official validation metrics and experiment ledger.
- [TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md](TRAJECTORY_GROUPED_SENSITIVITY_PROTOCOL.md):
  completed 24-cluster post-hoc sensitivity design, verified results, and
  interpretation limits.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): code, data, compute, and artifact record.
- [METHOD_DEFINITION.md](METHOD_DEFINITION.md): exact objective, tensors, sampling, coefficients, and gradient paths.
- [FROZEN_SELECTION.md](FROZEN_SELECTION.md): final validation-only method,
  seed, checkpoint, pooling rule, diagnostics, and no-more-tuning contract.
- [FINAL_TEST_RECEIPT.md](FINAL_TEST_RECEIPT.md): authoritative one-time test
  scores, receipt, artifact fingerprints, and interpretation boundary.
- [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md): final freeze and submission checks.
- [ARCHITECTURE_EXPERIMENTS.md](ARCHITECTURE_EXPERIMENTS.md): gated follow-up
  experiments and matched-control requirements.
- [BRIGHTSPACE_SUBMISSION.md](BRIGHTSPACE_SUBMISSION.md): December 13 package for team audit.

Machine-readable manifests, artifacts, checkpoints, and scorer receipts remain
in their native TSV, NPZ, TXT, and PT formats. Those files are evidence used by
the Markdown deliverables; converting binary or tabular runtime artifacts into
Markdown would make them unusable by the official tools.

Generated PDFs are not tracked as active deliverables because they become
stale when their Markdown sources change. Historical PDF snapshots are kept in
`docs/archive/`; regenerate final PDFs only after validation closes.
