# train_classifier_free

Config for `scripts/classifier/free/train_classifier_free.py`. It trains the **Classifier-free
Guidance Transformer (CFGT)**: a DT extended with a learned class embedding for the three families
plus a null class, so one network learns both the conditional and the unconditional distribution.

- `default.yaml`: the training settings, plus `label_dropout` (how often the family label is
  replaced by the null class during training)
- `model/`: `transformer.yaml` -> CFGT (`model=mlp` also exists but the report only uses the transformer)
- `optimizer/`: `adam.yaml` or `sgd.yaml`
- `loss_fn/`: `cross_entropy.yaml`

Results go to `results/train_classifier_free/`.
