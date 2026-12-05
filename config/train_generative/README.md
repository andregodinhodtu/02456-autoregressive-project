# train_generative

Config for `scripts/generative/train_generative.py`. It trains the two plain (unsteered) models of
the report: the **Baseline Multi Layer Perceptron (MLP)** and the **Decoder-only Transformer (DT)**.
Both predict the next token, with no family label.

- `default.yaml`: data paths, batch size, epochs, validation frequency, output folder (`results/train/`)
- `model/`: `mlp.yaml` -> MLP (fixed context window of 3 tokens), `transformer.yaml` -> DT
- `optimizer/`: `adam.yaml` or `sgd.yaml`
- `loss_fn/`: `cross_entropy.yaml`

Examples:

```bash
uv run python scripts/generative/train_generative.py model=mlp          # MLP
uv run python scripts/generative/train_generative.py model=transformer  # DT
```
