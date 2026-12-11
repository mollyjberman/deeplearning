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
| Training commit | Record from each completed job log/checkpoint |

## Job ledger

| Method | Training job | Extraction job | State | Runtime | Restarts |
|---|---:|---:|---|---:|---:|
| Prediction-only | 73536 | 73538 | TBD | TBD | TBD |
| VICReg | 73463 | 73472 | TBD | TBD | TBD |
| Legacy SIGReg | 73464 | 73473 | TBD | TBD | TBD |
| Corrected SIGReg | 73537 | 73539 | TBD | TBD | TBD |
| Hierarchical SIGReg | 73466 | 73475 | Completed | 00:03:22 | 12 |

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

Among artifacts accepted by the unchanged official scorer and containing finite
embeddings for every required ID, select the method with the lowest official
validation linear mean MSE. Break an exact tie using validation kNN mean MSE,
then the stronger label-free collapse diagnostic. Freeze this rule before viewing
test results, and do not change it in response to test performance.
