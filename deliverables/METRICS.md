# Final project metrics

## Experiment contract

| Field | Value |
|---|---|
| Dataset | active_matter, official fixed splits |
| Frames | 4 |
| Resolution | 224 x 224 |
| Seed | 42 |
| Matched training updates | 160 |
| Validation batches during training | 20 |
| Embedding rule | Global mean over all latent site axes |
| Selection split | Validation only |
| Training commit | `5a345e1` |

## Job ledger

| Method | Training job | Extraction job | State | Runtime | Restarts |
|---|---:|---:|---|---:|---:|
| Prediction-only | 73462 | TBD | TBD | TBD | TBD |
| VICReg | 73463 | TBD | TBD | TBD | TBD |
| Legacy SIGReg | 73464 | TBD | TBD | TBD | TBD |
| Corrected SIGReg | 73465 | TBD | TBD | TBD | TBD |
| Hierarchical SIGReg | 73466 | TBD | TBD | TBD | TBD |

## Official validation results

Lower MSE is better. Values must be copied directly from the unchanged official
scorer receipt.

| Method | Linear alpha | Linear zeta | Linear mean | Lambda | kNN alpha | kNN zeta | kNN mean | k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prediction-only | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| VICReg | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Legacy SIGReg | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Corrected SIGReg | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Hierarchical SIGReg | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## Collapse diagnostics

| Method | Effective rank | Mean std | Covariance penalty | Dynamic diagnostic |
|---|---:|---:|---:|---:|
| Prediction-only | TBD | TBD | TBD | TBD |
| VICReg | TBD | TBD | TBD | TBD |
| Legacy SIGReg | TBD | TBD | TBD | TBD |
| Corrected SIGReg | TBD | TBD | TBD | TBD |
| Hierarchical SIGReg | TBD | TBD | TBD | TBD |

## Selection rule

TBD before viewing test results. State the primary validation metric, tie-breaker,
and minimum artifact-validity requirements. Once written, do not change it in
response to test performance.
