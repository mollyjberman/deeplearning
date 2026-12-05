# Baseline Loss Tests

Run the local test suite from the repository root:

```bash
python -m pytest -q
```

`test_losses.py` documents numerical health, collapse response, gradients, tensor axes, the frozen VICReg reference, and the supplied BCS projection-reset behavior. `test_loss_factory.py` protects explicit configuration selection and early validation. `test_sigreg.py` checks corrected distribution matching, projection-state restoration, mixed precision, and CUDA when available. `test_distributed.py` ensures DDP wrappers are retained. `test_model_integration.py` checks configuration-to-model loss wiring.

The tests intentionally preserve `legacy_sigreg` as a reproducible baseline. A future corrected SIGReg must receive separate tests and must not change these legacy expectations.
