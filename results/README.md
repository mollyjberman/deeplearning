# Curated Results

This directory is for small, reviewable result summaries used in analysis and the final report.

Recommended tracked outputs:

- consolidated CSV tables with one row per method and seed;
- JSON diagnostic summaries;
- scripts or notebooks used to create final figures;
- figure captions and provenance notes.

Raw logs, checkpoints, and embedding files must remain under `/scratch` and are ignored by Git.

Compute label-free diagnostics from an exported embedding artifact with:

```bash
python scripts/compute_diagnostics.py artifacts/METHOD-SEED.npz \
  --output results/METHOD-SEED-val-diagnostics.json \
  --method METHOD --seed SEED --split val \
  --checkpoint /scratch/path/to/checkpoint.pt --step STEP
```

The command reads only the selected `X_train`, `X_val`, or `X_test` array. It
does not load physical labels. Use a fixed projection seed across methods and
reserve test diagnostics until the final method is frozen.
