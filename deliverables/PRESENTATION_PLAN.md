# Audit presentation production plan

This file turns the timed script into a concrete six-slide build. It uses
verified validation evidence and the completed one-time held-out receipt.

## Slide assets

1. **Question:** use one real active-matter frame exported from the provided
   dataset, with the short claim “anti-collapse must preserve physically
   useful, predictable information.” Do not use a synthetic flow image. State
   the measured tradeoff in the opening: stronger physical information can
   make the latent state harder for the JEPA predictor to forecast.
2. **Evaluation contract:** insert
   `figures/presentation/evaluation_contract.svg`. It places alpha and zeta
   strictly after the freeze divider and visually separates training,
   validation selection, and the one-time test.
3. **Collapse problem:** insert
   `figures/presentation/collapse_baselines.svg`. It presents prediction-only
   as the failure mode beside VICReg and hierarchical SIGReg controls. Keep the
   legacy/corrected projection-lifecycle distinction in the spoken narration
   or a small footer.
4. **Proposal:** insert `figures/presentation/multiscale_objective.svg`. The
   target branch is the same shared encoder, not an EMA encoder. Reveal
   its three lower overlays in sequence: pooled global; local and transition;
   sampled-site variance and covariance. Distinguish the project composition
   from the borrowed VICReg and SIGReg formulas verbally.
5. **Evidence and tradeoff:** insert
   `figures/presentation/confirmed_result.svg`. This presentation-specific
   figure contains the verified three-seed, 5,000-update validation means,
   geometry callout, direct clean-prediction comparison, and
   predictor-calibration result. Add a small footer: “24-trajectory post-hoc:
   advantage vs VICReg survives; hierarchical linear tied, kNN improved.”
   Reveal these sequentially. Use this instead of
   displaying the much denser `figures/confirmed_tradeoff` and
   `figures/confirmed_geometry` figures back-to-back.
6. **Conclusion:** use three large lines only: strongest frozen
   representation; non-collapse is not predictive alignment; predictor
   calibration recovers much of the gap. Put “three seeds; repeated validation
   selection; 24 trajectory clusters post-hoc” in a small footer. Add:
   “Held-out test: linear 0.2422; kNN 0.2990; one post-freeze evaluation.”

The generated SVG files are preferred for slides because they remain sharp at
any scale. Matching PNG copies are available for video editors that do not
support SVG. Rebuild them with:

```bash
python scripts/build_presentation_assets.py
```

## Recording checklist

- Target 3:45–3:55 and rehearse once with a visible timer.
- Use at least 28-point text and no terminal screenshots.
- Memorize the opening and final sentence.
- Speak slowly and audibly; do not accelerate through the result slide.
- Use one visual concept at a time so the audience never has to choose between
  reading and listening.
- Label 160-update results as pilot screens and the 5,000-update results as
  confirmation.
- Distinguish physical-parameter accessibility from non-collapse.
- Do not inspect held-out test performance before freezing the method,
  checkpoint, pooling rule, and selection rationale.

## Completed analysis

- Clean prediction audit: original Site-VICReg clean full-latent skill is
  approximately `0.51`; frozen-encoder predictor calibration raises it to
  approximately `0.79` while preserving the encoder bit-for-bit.
- Final selection: Site-VICReg seed 44, as recorded in
  `FROZEN_SELECTION.md`.
- Post-hoc trajectory sensitivity: equal-weighting 24 trajectories preserves
  Site-VICReg's linear and kNN advantage over VICReg, finds a linear tie with
  hierarchical SIGReg, and preserves a large kNN advantage over hierarchical.

## Final submission values

- `audit.npz` SHA-256: `02ec3b30b96488f28d9509367879225961b493340bb4c0f1e62bf8a068b02d93`.
- Official one-time test result: linear `0.2422`, kNN `0.2990`.
