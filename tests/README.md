# Baseline Loss Tests

Run the local test suite from the repository root:

```bash
python -m pytest -q
```

`test_losses.py` documents numerical health, collapse response, gradients, tensor axes, and the supplied BCS projection-reset behavior. `test_loss_factory.py` protects explicit configuration selection and early validation.

The tests intentionally preserve `legacy_sigreg` as a reproducible baseline. A future corrected SIGReg must receive separate tests and must not change these legacy expectations.
