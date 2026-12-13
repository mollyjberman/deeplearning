# Frozen validation selection

Validation closed on December 12, 2026 ET (December 13 UTC), before any
protected-test score was requested.

## Selected representation

- Method: Site-VICReg, coefficient 1.0.
- Seed: 44.
- Training updates: 5,000.
- Architecture: supplied convolutional JEPA, 2,857,968 total parameters.
- Checkpoint:
  `/scratch/mjb9467/fall26/checkpoints/confirm-site-vicreg-1p0-s44-75369/checkpoint-000005000.pt`.
- Pooling: deterministic mean over every non-batch, non-channel latent axis.
- Embedding dimension: 128.
- Validation linear mean MSE: 0.2206.
- Validation kNN mean MSE: 0.2259.

The selection followed the rule recorded before the Site-VICReg results were
viewed: require linear mean MSE at most 0.25, choose the lowest kNN mean MSE,
then break a tie with RankMe and participation ratio. Seed 44 is the best
eligible confirmed Site-VICReg artifact. No test result influenced the method,
coefficient, seed, checkpoint, or pooling rule.

## Final diagnostics

The original frozen seed-44 encoder has positive clean prediction skill:

- full-latent normalized MSE 0.4773 and persistence skill 0.5135;
- pooled normalized MSE 0.3131 and persistence skill 0.4731.

Predictor-only calibration for 500 clean training updates reduced full and
pooled normalized MSE to 0.2106 and 0.1370. The calibration receipt records
`encoder_unchanged=true` with encoder fingerprint
`834604db951852d2ce6b8ffbd51d8ff9c2ccb1853c1d922e56f0d163c2199b9e`.
Calibration is diagnostic only: it does not change the selected encoder,
pooling, validation probes, or submitted representation.

## Freeze contract

No additional validation-selected model, coefficient, architecture, pooling,
whitening, or postprocessing experiment may alter the submission. The final
artifact must be extracted from the checkpoint and pooling rule above. The
protected scorer may be invoked exactly once through the guarded finalization
script, and its result may not change this selection.

## Completed protected evaluation

The contract above was followed. The guarded scorer was invoked once on the
frozen seed-44 artifact and returned test linear mean MSE `0.2422` and kNN mean
MSE `0.2990`. The selection did not change. The verbatim receipt, component
metrics, and SHA-256 fingerprints are in
[FINAL_TEST_RECEIPT.md](FINAL_TEST_RECEIPT.md).

## Post-freeze sensitivity evidence

After the protected evaluation, job `77081` equal-weighted 24 validation
trajectories and ran 10,000 paired cluster-bootstrap draws. Site-VICReg's mean
advantage over VICReg remained positive for linear probes (`0.1378`, 95%
interval `[0.1008, 0.1777]`) and kNN (`0.1357`, `[0.0710, 0.2149]`). Relative
to hierarchical SIGReg, linear performance remained unresolved (`0.0026`,
`[-0.0244, 0.0308]`) and the Site-VICReg kNN advantage remained large
(`0.2504`, `[0.1568, 0.3538]`). This evidence is explicitly post-hoc and does
not modify the selection or authorize additional test access.
