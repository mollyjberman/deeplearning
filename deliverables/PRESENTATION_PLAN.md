# Audit presentation production plan

This file turns the timed script into a concrete six-slide build. It uses only
verified validation evidence; the ablation winner and held-out receipt remain
blank until their respective freeze points.

## Slide assets

1. **Question:** one active-matter frame and the claim “anti-collapse must be
   checked globally, locally, and over transitions.”
2. **Evaluation contract:** context frames → JEPA → frozen pooled embedding →
   validation probe. Put alpha and zeta strictly after the freeze divider.
3. **Baseline audit:** prediction-only, VICReg, legacy SIGReg, corrected SIGReg;
   identify the repaired projection lifecycle as an implementation correction.
4. **Proposal:** show global, local, and dynamic views of the hierarchical
   objective. Add the hybrid as the geometry-motivated follow-up.
5. **Evidence:** use `figures/validation_probe_mse` and
   `figures/participation_vs_linear_mse`. State: hierarchical has the best
   short-run linear MSE (0.2283), while VICReg has healthier pooled geometry
   and better kNN MSE. Lower MSE is better.
6. **Conclusion:** insert the geometry-ablation winner, its medium confirmation
   mean and seed spread, the principal limitation, and the one-time test
   receipt only after selection is frozen.

## Recording checklist

- Target 3:45–3:55 and rehearse once with a visible timer.
- Use at least 28-point text and no terminal screenshots.
- Say “matched warmup-only screen” for the 160-update results; never call them
  converged.
- Distinguish physical-parameter accessibility from non-collapse.
- Do not mention a geometry ablation as a winner until job 73926 scores it.
- Do not inspect held-out test performance before freezing the method,
  checkpoint, pooling rule, and selection rationale.

## Final values still required

- Geometry-ablation validation winner and diagnostics.
- Three-seed, 5,000-update confirmation mean and spread.
- Selected checkpoint and SHA-256.
- `audit.npz` SHA-256 and official one-time test receipt.
