# Brightspace submission — team audit

## Due December 13 at 11:59 PM

Submit only:

1. A four-minute presentation video.
2. `audit.npz` containing the frozen JEPA encoder embeddings in the exact
   format accepted by the protected `score.py`.
3. The receipt line printed by `python score.py --test audit.npz`.

The report and other final deliverables are due December 21 and must not be
included in this earlier assignment.

## Method-freeze rule

Before test scoring, record in [METRICS.md](METRICS.md):

- the selected method and checkpoint;
- the primary validation metric;
- the tie-break rule;
- artifact validity checks;
- confirmation that no test result influenced the selection.

After this is recorded, run the guarded finalization script once. Do not score
several methods on test and choose the best test result.

## Expected cluster outputs

- Final artifact: `/scratch/mjb9467/fall26/submission/audit.npz`
- Test output: `/scratch/mjb9467/fall26/submission/audit-test-output.txt`
- Hash record: `/scratch/mjb9467/fall26/submission/audit-sha256.txt`

Download `audit.npz` and retain the complete test output. Copy the line beginning
with `receipt audit.npz` exactly as printed.

## Completed protected evaluation

The guarded evaluation completed once. The official test result is linear mean
MSE `0.2422` and kNN mean MSE `0.2990`. The artifact, test output, and hash
record were downloaded and preserved. See `FINAL_TEST_RECEIPT.md` for the
verbatim receipt and fingerprints. The remaining action is uploading those
files with the final video.

The later 24-cluster trajectory-grouped validation sensitivity is post-hoc and
does not alter the artifact, receipt, or upload set. It strengthens the
validation comparison with VICReg and the hierarchical kNN comparison while
leaving the hierarchical linear comparison as a tie.
