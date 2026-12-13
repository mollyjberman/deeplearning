# Final submission checklist

## Brightspace deadline — December 13, 11:59 PM

- [ ] Four-minute individual video is exported and plays correctly.
- [x] Final selected artifact is named exactly `audit.npz`.
- [x] `python score.py --test audit.npz` accepted the artifact.
- [x] The printed receipt line is saved verbatim.
- [ ] Video, `audit.npz`, and receipt are uploaded to the correct assignment.
- [ ] Report and later deliverables are not uploaded to this assignment.

## Final report deadline — December 21, 11:59 PM

## Experiments

- [x] Required short-run baseline matrix completed successfully.
- [x] Hierarchical, VICReg, and Site-VICReg confirmations completed for seeds
  42--44 at 5,000 updates.
- [x] Registered clean-prediction and predictor-calibration audits completed.
- [x] Every selected checkpoint is readable and finite.
- [x] Deterministic embeddings contain every expected ID exactly once.
- [x] Official validation scorer accepted all artifacts.
- [x] Validation results were copied into `METRICS.md` without transcription errors.
- [x] The 24-cluster trajectory-grouped sensitivity completed and both saved
      reports passed their SHA-256 checks.
- [x] Selection rule and seed-44 checkpoint were frozen before test evaluation.
- [x] Final test scorer was run no more than required by the brief.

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
- [x] Checkpoint and artifact SHA-256 hashes are recorded.
- [ ] Requirements and environment details are archived.
- [x] Slurm logs and scorer receipts are preserved.
- [ ] Backbone weights and evaluation code are included or linked.
- [x] `archive_compute_accounting.sh` was rerun after the final queued job.
- [x] `archive_reproducibility.sh` completed in the project Conda environment.
- [x] Official scorer, checkpoints, artifacts, and frozen `audit.npz` hashes are retained.
- [x] Post-hoc grouped-sensitivity JSON, Markdown, and hash ledger are retained.
- [x] The protected test scorer was invoked only after the validation freeze.

## Report and video

- [x] No placeholder, stale pending-job claim, or provisional selection
  language remains in the final exported report.
- [x] Metrics agree across report, video, receipts, and `METRICS.md`.
- [ ] Report meets the required ICML style and page limit after export.
- [ ] Video stays within the four-minute duration.
- [ ] Final limitations and negative results are stated honestly.
