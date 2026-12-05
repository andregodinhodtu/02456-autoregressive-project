# generate_classifier_free

Config for `scripts/classifier/free/generate_classifier_free.py`. It generates sequences with the
**CFGT** using classifier-free guidance: the model is run once on the target family and once on the
null label, and the two predictions are extrapolated.

- `default.yaml`: which trained model to load, number of sequences, and the guidance settings:
  - `family`: `null` = unguided, or `AcyP` / `HPr` / `HU` to steer toward a family
  - `guidance_scale`: the omega of the report (`0` = plain conditional, `-1` = unconditional)
  - `temperature`: sampling temperature

Results go to `results/generate_classifier_free/`.
