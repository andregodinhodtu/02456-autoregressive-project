# generate_classifier_guidance

Config for `scripts/classifier/guidance/generate_classifier_guidance.py`. It generates sequences
with classifier guidance: at each step the **DT** gives the next-token distribution, the **GCT**
head scores each candidate against the target family, and the two are added in log space.

- `default.yaml`: which DT and head to load, number of sequences, and the guidance settings:
  - `family`: `null` = unguided, or `AcyP` / `HPr` / `HU` to steer toward a family
  - `guidance_scale`: the lambda of the report (`0` = no steering)
  - `temperature`: sampling temperature

The generated sequences (CSV) go to `results/sequences/steered_guided/`. Logs go to
`results/generate_classifier_guidance/`.
