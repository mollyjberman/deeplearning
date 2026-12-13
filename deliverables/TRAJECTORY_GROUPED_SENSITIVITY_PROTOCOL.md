# Post-hoc trajectory-grouped sensitivity protocol

## Status and scope

This analysis was specified after the Site-VICReg seed-44 submission artifact
was frozen and after its one protected-test evaluation, then completed as job
`77081`. It is a validation-only sensitivity check. It cannot change the selected method, coefficient, seed,
checkpoint, pooling rule, artifact, or any reported protected-test result.

Its narrow question is whether the validation conclusion is driven by treating
multiple overlapping windows from the same physical trajectory as if they were
independent observations.

## Grouping rule

Scorer-compatible IDs are `file_id:object_id:t0`. The dataset and trajectory
sampler define `file_id:object_id` as the physical trajectory. The primary
cluster is therefore `(file_id, object_id)`, parsed from the right so a filename
containing a colon remains valid. Because alpha and zeta are stored at file
level, grouping by `file_id` is an optional stricter secondary sensitivity
analysis, not the primary project definition of trajectory.

## Estimand

For every frozen artifact and seed:

1. Fit feature and target normalization on training windows only.
2. Fit the existing ridge and kNN probe grids on the complete training split.
3. Select ridge penalty and neighbor count once using the complete validation
   split, matching the current scorer workflow.
4. Freeze validation predictions.
5. Compute squared alpha and zeta error per validation window.
6. Average errors within trajectory, then average trajectories with equal
   weight.

This preserves the existing downstream-probe question. Averaging embeddings
before fitting a probe would define a different evaluation and is deliberately
not used.

## Paired uncertainty calculation

Site-VICReg and each baseline are aligned on identical trajectory keys. A
fixed-seed cluster bootstrap resamples those keys with replacement and uses the
same draw for both methods. The reported difference is

`baseline MSE - Site-VICReg MSE`,

so positive values favor Site-VICReg. Report 10,000-draw percentile intervals
for alpha, zeta, and their arithmetic mean. Report every training seed
separately and the ordinary three-seed mean +/- sample standard deviation. A
seed-averaged trajectory bootstrap may also be reported, but it is conditional
on seeds 42, 43, and 44; three seeds are too few for a reliable population-level
seed uncertainty interval.

## Required interpretation limits

- The procedure is post-hoc and the full validation split already influenced
  probe hyperparameters and model selection.
- It reduces pseudoreplication from overlapping windows but does not remove
  repeated-validation selection bias.
- It does not create additional independent training seeds.
- Trajectories in the same file or physical condition may remain dependent.
- Equal-trajectory weighting is a sensitivity analysis, not a replacement for
  the official window-weighted score.
- No p-value is reported and no protected-test data are opened.

## Verified result

The completed analysis used 24 trajectory clusters and 10,000 paired draws.
The reported differences are baseline MSE minus Site-VICReg MSE.

| Baseline | Probe | Alpha difference | Zeta difference | Mean difference | Mean 95% interval |
|---|---|---:|---:|---:|---:|
| VICReg | Linear | 0.1326 | 0.1430 | 0.1378 | [0.1008, 0.1777] |
| VICReg | kNN | 0.1867 | 0.0847 | 0.1357 | [0.0710, 0.2149] |
| Hierarchical SIGReg | Linear | -0.0031 | 0.0083 | 0.0026 | [-0.0244, 0.0308] |
| Hierarchical SIGReg | kNN | 0.1095 | 0.3914 | 0.2504 | [0.1568, 0.3538] |

The result supports Site-VICReg over VICReg for both aggregate probes and over
hierarchical SIGReg for kNN. It supports a tie, not superiority, for the linear
comparison with hierarchical SIGReg. The generated JSON and Markdown outputs
both passed their recorded SHA-256 checks.

## Execution

Run `scripts/trajectory_grouped_sensitivity.py` with the nine matched
confirmation artifacts: Site-VICReg, VICReg, and hierarchical SIGReg for seeds
42, 43, and 44. Save both JSON and Markdown outputs beneath the archived
experiment directory. The reviewed result is incorporated into `METRICS.md`
and `FINAL_REPORT.md` after checking artifact paths, cluster counts, selected
probe hyperparameters, interval direction, and the no-test receipt.
