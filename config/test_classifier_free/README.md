# test_classifier_free

Config for `scripts/classifier/free/test_classifier_free.py`. It runs a trained **CFGT** on the test
set and reports the next-token cross-entropy.

- `default.yaml`: which trained model to load (`trained_model.name`), test data path, batch size
- `loss_fn/`: `cross_entropy.yaml`

Results go to `results/test_classifier_free/`.
