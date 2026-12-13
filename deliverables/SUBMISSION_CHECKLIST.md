# Final submission checklist

## Brightspace deadline — December 13, 11:59 PM

- [ ] Four-minute individual video is exported and plays correctly.
- [ ] Final selected artifact is named exactly `audit.npz`.
- [ ] `python score.py --test audit.npz` accepted the artifact.
- [ ] The printed receipt line is saved verbatim.
- [ ] Video, `audit.npz`, and receipt are uploaded to the correct assignment.
- [ ] Report and later deliverables are not uploaded to this assignment.

## Final report deadline — December 21, 11:59 PM

## Experiments

- [x] Required short-run baseline matrix completed successfully.
- [x] Hierarchical, VICReg, and Site-VICReg confirmations completed for seeds
  42--44 at 5,000 updates.
- [ ] Registered clean-prediction and predictor-calibration audits completed or
  were explicitly excluded before validation closed.
- [ ] Every selected checkpoint is readable and finite.
- [ ] Deterministic embeddings contain every expected ID exactly once.
- [ ] Official validation scorer accepted all artifacts.
- [ ] Validation results were copied into `METRICS.md` without transcription errors.
- [ ] Selection rule was frozen before any test evaluation.
- [ ] Final test scorer was run no more than required by the brief.

## Scientific integrity

- [ ] Smoke results are not presented as scientific evidence.
- [ ] Short runs are labeled as short fixed-budget experiments.
- [ ] All methods share data, architecture, seed, update budget, and pooling.
- [ ] Alpha and zeta were excluded from representation training.
- [ ] Pilot point estimates are labeled single-seed and confirmation results
  report three-seed mean and sample standard deviation.
- [ ] VICReg, SIGReg, JEPA, and related anti-collapse work are cited without
  claiming their underlying criteria as project inventions.

## Reproducibility

- [ ] Commit, config, job IDs, seeds, and runtime are recorded.
- [ ] Checkpoint and artifact SHA-256 hashes are recorded.
- [ ] Requirements and environment details are archived.
- [ ] Slurm logs and scorer receipts are preserved.
- [ ] Backbone weights and evaluation code are included or linked.
- [ ] `archive_compute_accounting.sh` was rerun after the final queued job.
- [ ] `archive_reproducibility.sh` completed in the project Conda environment.
- [ ] Official scorer, checkpoints, artifacts, and frozen `audit.npz` hashes are retained.
- [ ] The protected test scorer was invoked only after the validation freeze.

## Report and video

- [ ] No placeholder, stale pending-job claim, or provisional selection
  language remains in the final exported report.
- [ ] Metrics agree across report, video, receipts, and `METRICS.md`.
- [ ] Report meets the required ICML style and page limit after export.
- [ ] Video stays within the four-minute duration.
- [ ] Final limitations and negative results are stated honestly.
