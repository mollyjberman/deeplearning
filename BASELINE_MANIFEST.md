# Baseline and Evaluation Manifest

This manifest freezes the starting point for the anti-collapse implementation. It was recorded before changing training or loss behavior.

## Repository state

- Recorded: 2026-12-05
- Baseline branch: `main`
- Baseline commit: `f9a49ce831f6ef6bc3bb8d54a71eaf9b3dc51d29`
- Implementation branch: `feature/hierarchical-anticollapse`
- Upstream baseline remote: `https://github.com/helenqu/physical-representation-learning`
- Working remote: `git@github.com:mollyjberman/deeplearning.git`

The working tree was clean when the implementation branch was created.

## Protected official evaluation

The project copy of `score.py` was compared byte-for-byte with the supplied file at `../final-project-fall-26/score.py`.

- SHA-256: `da90da7af1105309292f34177423630ad01d34e120fd59ace12d6ba3f281f00c`
- Comparison result: identical

Run the verifier before producing official validation or test results:

```bash
./scripts/verify_official_scorer.sh
```

Do not modify `score.py`. Any helper or exploratory evaluation belongs in a different file. Official results must always use the protected scorer.

## Baseline source fingerprints

| File | SHA-256 |
|---|---|
| `configs/train_activematter_fall26.yaml` | `2423dcde37e0a29fab86f4d4d5963eb5f99f50ebe05cdb029c75f69701ccfa48` |
| `physics_jepa/model.py` | `18bdece6100e5614073bfe3d4d595ed1c42b0622d74040f0ecd7cb803e0fc5bf` |
| `physics_jepa/train.py` | `3b733c66dfc4cba92879a7b755bbfd4d9c996eb0517dabf383158ac25f56da7e` |

Future reports should identify both the baseline commit and the final implementation commit. This table is not expected to remain equal after implementation.

## Baseline behavior to preserve and test

### VICReg

- The default JEPA loss is constructed by `get_model_and_loss_cnn`.
- Prediction and target tensors have shape `(B, C, T, H, W)`.
- `vicreg_loss_3d` reshapes each tensor to `(B*T*H*W, C)`.
- Rows are shuffled, divided into chunks, and passed to `vicreg_loss`.
- The objective combines representation MSE, a per-coordinate standard-deviation floor, and grouped off-diagonal covariance penalties.

The first refactor must preserve this numerical behavior before making any deliberate improvement.

### Supplied SIGReg/BCS path

- It is selected only when `model.loss == "gaussian_matching"`.
- `vicreg_loss_bcs` constructs a new `BCS` instance inside each function call.
- `BCS.step` therefore begins at zero for every call under the current path.
- Projection directions are seeded from that step.
- The tensors are reshaped from `(B, C, T, H, W)` to `(B, T*H*W*C)`.
- The supplied reference config includes BCS coefficients but does not set `model.loss: gaussian_matching`; its default run therefore uses VICReg.

These observations must be demonstrated by tests before introducing corrected SIGReg. Preserve this implementation under the explicit name `legacy_sigreg` for reproducibility.

## Baseline test evidence

Step 3 added permanent tests under `tests/`. Run them with:

```bash
python -m pytest -q
```

The tests establish that:

- prediction-only loss is exactly scaled MSE;
- VICReg produces finite gradients;
- its variance term detects a constant representation;
- its covariance term detects duplicated dimensions;
- VICReg treats spatial-temporal sites as samples and channels as features;
- legacy SIGReg produces finite gradients;
- the legacy wrapper repeats the same projection sequence on every call;
- a persistent `BCS` object would advance its projection sequence;
- legacy SIGReg instead treats each full video as one flattened feature vector;
- unknown loss names and invalid slice counts fail clearly.

These tests document baseline behavior. They do not make the legacy behavior scientifically correct; corrected SIGReg is a separate implementation step.

## Architecture behavior held fixed

The supplied JEPA uses the same encoder for context and target, and gradients
flow through both branches. It does not use target stop-gradient or a momentum
target encoder. This behavior is held fixed for the primary loss comparison.
Adding stop-gradient or an EMA target would be an architecture change and would
require rerunning every baseline with the same architecture.

The historical multi-GPU wrapper assignment discarded the constructed DDP
objects. The implementation branch replaces the list with the retained DDP
wrappers. `legacy_sigreg` is explicitly single-process-only because its supplied
distributed aggregation calls an unavailable API; corrected `sigreg` implements
differentiable global aggregation.

## Fixed assignment invariants

- Train from scratch on `active_matter` only.
- Never use `alpha` or `zeta` labels in representation learning.
- Do not alter the dataset splits.
- Freeze the encoder for downstream evaluation.
- Use continuous regression with the official ridge and kNN protocol.
- Do not use test results for tuning or model selection.
- Keep exported embedding dimension at or below 1024.
- Keep total model size strictly below 100 million parameters.

## Generated-output policy

Large or machine-generated outputs must remain outside Git:

- dataset files and caches;
- checkpoints;
- embedding `.npz` files;
- raw Slurm logs;
- W&B run data;
- temporary diagnostic arrays.

On NYU Burst these belong under `/scratch/mjb9467/fall26`. The tracked `artifacts/`, `experiments/`, and `results/` documentation describes provenance and results without storing large payloads.
