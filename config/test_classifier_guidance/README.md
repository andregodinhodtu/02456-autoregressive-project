# test_classifier_guidance

Config for `scripts/classifier/guidance/test_classifier_guidance.py`. It runs the trained **GCT** on
the test set and reports the cross-entropy and accuracy of its family prediction.

- `default.yaml`: which DT and head to load (`trained_models.transformer`, `trained_models.head`),
  test data path, batch size
- `loss_fn/`: `cross_entropy.yaml`

Results go to `results/test_classifier_guidance/`.
