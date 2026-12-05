# config

Hydra config files for every script in `scripts/`. Each folder holds the settings for one script.

The report names four models:

- **MLP** - Baseline Multi Layer Perceptron
- **DT** - Decoder-only Transformer
- **GCT** - Guidance Classifier Transformer (classifier guidance)
- **CFGT** - Classifier-free Guidance Transformer

The `*_generative` folders cover the two plain (unsteered) models, MLP and DT: both are chosen in
the same folder with `model=mlp` or `model=transformer`.

| Step | Plain models (MLP, DT) | Classifier-free guidance (CFGT) | Classifier guidance (GCT) |
|---|---|---|---|
| Train | `train_generative` | `train_classifier_free` | `train_classifier_guidance` |
| Test | `test_generative` | `test_classifier_free` | `test_classifier_guidance` |
| Generate | `generate_generative` | `generate_classifier_free` | `generate_classifier_guidance` |

Each folder has a `default.yaml` with the main settings. Subfolders such as `model/`, `optimizer/`
and `loss_fn/` hold options you can swap from the command line, e.g. `model=transformer optimizer=sgd`.
