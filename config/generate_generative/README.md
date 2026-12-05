# generate_generative

Config for `scripts/generative/generate_generative.py`. It samples new protein sequences from a
trained plain model (**MLP** or **DT**). There is no steering here, so the model emits whatever its
training distribution points to.

- `default.yaml`: which trained model to load (`trained_model.name`), batch size, seed

Results go to `results/generative/`.
