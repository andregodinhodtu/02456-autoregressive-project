# test_generative

Config for `scripts/generative/test_generative.py`. It runs a trained plain model (**MLP** or **DT**)
on the test set and reports the next-token cross-entropy.

- `default.yaml`: which trained model to load (`trained_model.name`), test data path, batch size
- `loss_fn/`: `cross_entropy.yaml`

Results go to `results/test/`.
