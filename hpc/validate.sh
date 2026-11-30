#!/bin/sh
#BSUB -q gpuv100
#BSUB -J validate
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 12:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/validate_%J.out
#BSUB -e hpc/logs/validate_%J.err

# The whole validation, every sample set at once:   bsub < hpc/validate.sh
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights.
#
# Three stages, in order:
#   1. sequence metrics for every set in ONE eval.py run, grouped by `setting`, into
#      results/eval/validation/ - validity, novelty, uniqueness, entropy, k-mer divergence,
#      within-set diversity and the nearest-neighbour family fractions. No GPU needed.
#   2. structures, one eval.py --fold per set into results/eval/<name>/. A set whose pdb/ is
#      already there is skipped, so re-submitting this job only folds what is new.
#   3. compare_structures.py across every folded set, with control_real supplying the TM panel.
#
# A sample CSV that does not exist yet is skipped with a message rather than failing the job, so
# this can be submitted before every model has been sampled.
#
# FOLD_LIMIT folds only the first N sequences of each set. Folding is the expensive stage - 256
# sequences per set, and a 3-family x 4-lambda sweep is twelve sets - so a sweep is worth folding
# at FOLD_LIMIT=64 to find the lambda you want, and then once at full size for that one.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd /dtu/blackhole/08/223976/02456-autoregressive-project
source hpc/env.sh   # uv on the PATH, caches off the home quota

FOLD_LIMIT="${FOLD_LIMIT:-}"

# control_real comes first: it is the reference panel in stage 3 and the yardstick for every
# number in stage 1.
SETS=""
for candidate in \
    results/sequences/control_real.csv \
    results/sequences/control_shuffled.csv \
    results/sequences/mlp/simple_mlp_baseline_256seq.csv \
    results/sequences/transformer/best_transformer_256seq.csv \
    results/sequences/steered_guided/*.csv
do
    if [ -f "$candidate" ]; then
        SETS="$SETS $candidate"
    else
        echo "skipping $candidate: not there yet"
    fi
done

if [ -z "$SETS" ]; then
    echo "no sample CSVs found; nothing to do" >&2
    exit 1
fi

echo
echo "================ 1. sequence metrics, every set in one run ================"
uv run python eval/collect_samples.py --out results/sequences/validation_set.csv $SETS
uv run python eval/eval.py --samples results/sequences/validation_set.csv \
    --out results/eval/validation

echo
echo "================ 2. structures, one set at a time ================"
for samples in $SETS; do
    name=$(basename "$samples" .csv)
    if [ -d "results/eval/$name/pdb" ]; then
        echo "skipping $name: results/eval/$name/pdb is already there"
        continue
    fi
    echo "--- folding $name"
    # shellcheck disable=SC2086  # an empty FOLD_LIMIT must expand to no argument at all
    uv run --group eval python eval/eval.py --samples "$samples" --fold \
        --out "results/eval/$name" ${FOLD_LIMIT:+--limit $FOLD_LIMIT}
done

echo
echo "================ 3. comparing the folded sets ================"
FOLDED=""
for samples in $SETS; do
    name=$(basename "$samples" .csv)
    [ -d "results/eval/$name/pdb" ] && FOLDED="$FOLDED $name=results/eval/$name"
done

if [ -z "$FOLDED" ]; then
    echo "nothing folded, so no comparison" >&2
    exit 0
fi

uv run --group eval python eval/compare_structures.py --out results/structure_comparison \
    --reference control_real --sets $FOLDED

echo
echo "done. results/eval/validation/summary.csv is the sequence table,"
echo "results/structure_comparison/summary.csv the structural one."
