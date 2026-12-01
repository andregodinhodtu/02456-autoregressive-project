"""Concatenate several sample CSVs into one, so eval.py scores them in a single run.

Everything eval.py reports is per `setting`, so stacking the sets into one file gives one
summary.csv row per set - the comparison table - and builds the reference index once instead of
once per set. A file that already has a `setting` column, which is what the guided generation
writes, keeps it; one that does not is named after itself.

Ids are rewritten as <setting>_<n>, because every file numbers its own rows from zero and with
--fold the structures are named after the id: colliding ids would overwrite each other's PDBs.

Two files that carry the same `setting` are one set to eval.py, however they are named, since the
column is what the grouping reads. Sweeping seeds therefore belongs in `setting` itself.

Example:
    uv run python eval/collect_samples.py --out results/sequences/validation_set.csv \\
        results/sequences/control_real.csv \\
        results/sequences/control_shuffled.csv \\
        results/sequences/transformer/best_transformer_256seq.csv \\
        results/sequences/steered_guided/*.csv \\
        results/sequences/steered_cfg/*.csv 

    uv run python eval/eval.py --samples results/sequences/validation_set.csv \\
        --out results/eval/validation
"""

import argparse
from pathlib import Path

import pandas as pd

from protgen.metrics import read_sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", nargs="+", help="the sample CSVs to stack")
    parser.add_argument("--out", required=True, help="the combined CSV")
    args = parser.parse_args()

    frames = []
    for path in args.samples:
        try:
            frame = read_sequences(path)
        except (OSError, ValueError) as error:
            raise SystemExit(str(error))
        # `length` is derived from the sequence by whoever reads this file next, so carrying it
        # would be one more column that can disagree with the sequence beside it.
        frame = frame.drop(columns="length")
        frame["id"] = [f"{setting}_{i}" for i, setting in enumerate(frame["setting"])]
        frames.append(frame)
        print(f"{len(frame):5d}  {frame['setting'].iloc[0]:<32}  {path}")

    combined = pd.concat(frames, ignore_index=True)

    settings = combined["setting"].value_counts()
    pooled = settings[settings > max(len(frame) for frame in frames)]
    for setting, n in pooled.items():
        print(f"warning: `{setting}` appears in more than one file and is one set of {n} "
              f"sequences to eval.py")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    print(f"\n{len(combined)} sequences in {combined['setting'].nunique()} sets -> {out}")


if __name__ == "__main__":
    main()
