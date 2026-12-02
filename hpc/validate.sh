#!/bin/sh
#BSUB -q gpuv100
#BSUB -J validate
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 12:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/validate_%J.out
#BSUB -e hpc/logs/validate_%J.err

# Validate every sample set there is, sequences and structures:   bsub < hpc/validate.sh
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights. A sample CSV that has not been generated yet is skipped with a message rather
# than failing the job, so this can be submitted while generation is still running.
#
# Walltime: folding is the whole cost, at roughly 40 minutes per 256-sequence set on a V100 -
# hpc/eval_mlp.sh did three of them inside 2:00. With both sweeps there are now 37 sample sets:
# 3 families x 5 lambdas plus a baseline from hpc/generate_classifier_guidance.sh, 3 families x
# 6 omegas plus a baseline from hpc/generate_classifier_free.sh, and the controls, the MLP and
# the transformer. That is nowhere near 12:00 at full size. Set LIMIT below to fold a subsample
# of each set, find the scales worth having, and then fold those at full size. Sets already
# folded are skipped, so that second submission only does the new work.
#
# Stage 1 needs no GPU. To get the sequence table - which is where the steering result actually
# lives - without queueing, run those two commands on the login node instead.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd /dtu/blackhole/08/223976/02456-autoregressive-project
source hpc/env.sh

# Sequences per set to fold, empty for all of them. Only stage 2 reads it.
LIMIT=

# control_real first: it is the yardstick for every number in stage 1 and the TM-score panel in
# stage 3. The guided sets are a glob because there is one CSV per family and lambda.
SETS=""
for samples in \
    results/sequences/control_real.csv \
    results/sequences/control_shuffled.csv \
    results/sequences/mlp/simple_mlp_baseline_256seq.csv \
    results/sequences/transformer/best_transformer_256seq.csv \
    results/sequences/steered_guided/*.csv \
    results/sequences/steered_cfg/*.csv
do
    if [ -f "$samples" ]; then
        SETS="$SETS $samples"
    else
        echo "skipping $samples: not there yet"
    fi
done

# Every set in one eval.py run, grouped by the `setting` column each CSV carries: validity,
# novelty, uniqueness, entropy, k-mer divergence, within-set diversity and the nearest-neighbour
# family fractions. One run rather than one per set, so the reference is indexed once.
uv run python eval/collect_samples.py --out results/sequences/validation_set.csv $SETS
uv run python eval/eval.py --samples results/sequences/validation_set.csv \
    --out results/eval/validation

# The structures, one set per directory, because compare_structures.py takes a directory as a
# set and a combined --fold run would pile every lambda into one pdb/. A set whose pdb/ is already
# there is left alone: control_real, control_shuffled and the MLP baseline are folded already.
for samples in $SETS; do
    name=$(basename "$samples" .csv)
    if [ -d "results/eval/$name/pdb" ]; then
        echo "skipping $name: already folded"
        continue
    fi
    uv run --group eval python eval/eval.py --samples "$samples" --fold \
        --out "results/eval/$name" ${LIMIT:+--limit $LIMIT}
done

# mean_plddt back into the combined table. The run that wrote validation/summary.csv is the one
# without --fold, because folding 10k sequences at once neither fits the wall nor keeps the sets in
# separate pdb/ directories, so the column is missing from it. Every per-set run above writes its
# own summary.csv indexed by the same `setting` string the sample CSVs carry, so the column joins
# straight back on. A set that has not been folded stays empty rather than failing this.
uv run python - <<'EOF'
import pandas as pd
from pathlib import Path

combined = Path("results/eval/validation/summary.csv")
summary = pd.read_csv(combined, index_col="setting")

folded = [pd.read_csv(path, index_col="setting")
          for path in sorted(Path("results/eval").glob("*/summary.csv"))
          if path.parent.name != "validation"]
plddt = pd.concat(folded).get("mean_plddt") if folded else None

if plddt is None:
    summary["mean_plddt"] = float("nan")
else:
    # Directories left over from an unrelated run can repeat a `setting`, and reindex refuses a
    # duplicated index, so the first row for each one wins.
    summary["mean_plddt"] = plddt[~plddt.index.duplicated()].reindex(summary.index)

summary.to_csv(combined)
print(f"mean_plddt joined for {summary['mean_plddt'].notna().sum()} of {len(summary)} sets")
EOF

# 3. Fold, secondary structure, compactness and structural diversity across the sets that have
# structures, with control_real as the panel of real folds to score against.
FOLDED=""
for samples in $SETS; do
    name=$(basename "$samples" .csv)
    [ -d "results/eval/$name/pdb" ] && FOLDED="$FOLDED $name=results/eval/$name"
done
uv run --group eval python eval/compare_structures.py --out results/structure_comparison \
    --reference control_real --sets $FOLDED
