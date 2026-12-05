# scripts

Every script here is run with `uv run python scripts/<path>.py` and takes its settings from the
matching folder in `config/` (same name). The models are the four of the report:

- **MLP** - Baseline Multi Layer Perceptron
- **DT** - Decoder-only Transformer
- **GCT** - Guidance Classifier Transformer (classifier guidance)
- **CFGT** - Classifier-free Guidance Transformer

## `generative/` - the plain models (MLP and DT)

| Script | What it does |
|---|---|
| `train_generative.py` | Trains the MLP (`model=mlp`) or the DT (`model=transformer`) on next-token prediction. |
| `test_generative.py` | Scores a trained MLP or DT on the test split. |
| `generate_generative.py` | Samples sequences from a trained MLP or DT, with no steering. |
| `summarize_sweeps_generative.py` | Collects the best validation loss of every run in a sweep folder into one table. |

## `classifier/guidance/` - classifier guidance (GCT)

| Script | What it does |
|---|---|
| `train_classifier_guidance.py` | Trains the classifier head on top of a frozen DT. |
| `test_classifier_guidance.py` | Scores the head on the test split (loss and family accuracy). |
| `generate_classifier_guidance.py` | Generates with the DT steered by the head, at guidance scale lambda. |
| `summarize_sweeps_classifier_guidance.py` | Sweep table, as above. |

## `classifier/free/` - classifier-free guidance (CFGT)

| Script | What it does |
|---|---|
| `train_classifier_free.py` | Trains the CFGT, with the family label dropped to the null class at rate `label_dropout`. |
| `test_classifier_free.py` | Scores a trained CFGT on the test split. |
| `generate_classifier_free.py` | Generates with the CFGT at guidance scale omega. |
| `summarize_sweeps_classifier_free.py` | Sweep table, as above. |

## Typical order

1. `train_*` (sweep the grid), then `summarize_sweeps_*` to pick the best run.
2. `test_*` on the selected model.
3. `generate_*` to produce sequences, then the evaluation pipeline in `eval/`.
