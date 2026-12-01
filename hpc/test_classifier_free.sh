#!/bin/sh
#BSUB -q gpuv100
#BSUB -J test_cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 1:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -o hpc/logs/test_%J.out
#BSUB -e hpc/logs/test_%J.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd /dtu/blackhole/12/223826/02456-autoregressive-project
source hpc/env.sh   # uv on the PATH, caches off the home quota


uv run python scripts/classifier/free/test_classifier_free.py trained_model.name=CFGTransformer/best_cfgt
