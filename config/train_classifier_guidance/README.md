# train_classifier_guidance

Config for `scripts/classifier/guidance/train_classifier_guidance.py`. It trains the **Guidance
Classifier Transformer (GCT)**: a trained DT with its weights frozen, plus a trainable classifier
head on top that predicts the protein family from every prefix.

- `default.yaml`: which trained DT to use (`trained_model.name`), data paths, training settings
- `head/`: `head_ffnn.yaml` (`num_layers: 0` makes it a linear probe)
- `optimizer/`: `adam.yaml` or `sgd.yaml`
- `loss_fn/`: `cross_entropy.yaml`

Results go to `results/train_classifier_guidance/`.
