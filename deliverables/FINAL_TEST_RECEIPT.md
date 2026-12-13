# Final protected-test receipt

The validation-selected Site-VICReg seed-44 representation was frozen before
test access. The protected scorer was then invoked once on the frozen artifact.
No test result influenced the method, coefficient, seed, checkpoint, pooling,
or postprocessing choice.

## Official result

| Split | Linear alpha | Linear zeta | Linear mean | Lambda | kNN alpha | kNN zeta | kNN mean | k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Test | 0.0688 | 0.4157 | **0.2422** | 10 | 0.1136 | 0.4845 | **0.2990** | 10 |

The artifact uses four frames and 128-dimensional embeddings. Seed 44 had
validation linear mean MSE `0.2206` and kNN mean MSE `0.2259`; the corresponding
test values are `0.2422` and `0.2990`. Alpha transfers better than zeta.

These test values establish held-out performance for the selected model. They
must not be used to claim a test-set victory over baselines, because baseline
test artifacts were deliberately not scored.

A later validation-only sensitivity analysis equal-weighted 24 trajectories.
It preserved Site-VICReg's comparison with VICReg and its kNN comparison with
hierarchical SIGReg, while leaving the hierarchical linear comparison tied.
Because it was post-freeze and did not access test, it does not modify this
receipt or the protected-test interpretation boundary.

## Receipt and fingerprints

```text
receipt audit.npz  file 02ec3b30b964  score.py da90da7af110  F 4  d 128  linear 0.2422  kNN 0.2990
```

- `audit.npz` SHA-256:
  `02ec3b30b96488f28d9509367879225961b493340bb4c0f1e62bf8a068b02d93`
- Official `score.py` SHA-256:
  `da90da7af1105309292f34177423630ad01d34e120fd59ace12d6ba3f281f00c`
- Source checkpoint SHA-256:
  `e150b324b828ad17ee457838a376cda12da60bc0a070ac8aa8581b644701410d`

The verified artifact contains finite `float32` embeddings with shapes
`(12950, 128)` for train, `(1776, 128)` for validation, and `(1924, 128)` for
test. The preserved cluster files are `audit.npz`, `audit-test-output.txt`, and
`audit-sha256.txt`; downloaded copies are stored in
`~/Desktop/audit-submission/`.
