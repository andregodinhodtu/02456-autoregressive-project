#!/bin/sh
#BSUB -q gpuv100
#BSUB -J gen_cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=16GB]"
#BSUB -o hpc/logs/gen_cfg_%J.out
#BSUB -e hpc/logs/gen_cfg_%J.err

# Classifier-free generation:   bsub < hpc/generate_classifier_free.sh


set -eu
cd /dtu/blackhole/12/223826/02456-autoregressive-project
source hpc/env.sh

TRANSFORMER=CFGTransformer/best_cfgt

# The unguided baseline, with omega = 0. It's the equivalent of a fully unlabeled input (baseline transformer)
uv run python scripts/classifier/free/generate_classifier_free.py \
    trained_model.name=$TRANSFORMER \
    generate.family=null 

# The omega / family sweep for the report: does guidance trade sequence quality for family
# accuracy, and where does it break? 3 families x 5 omegas = 15 runs, into sweeps/.
# omega=0 is in the grid because it differs from the baseline above: it is conditonnal generation without any unlabeled data
uv run python scripts/classifier/free/generate_classifier_free.py -m \
    trained_model.name=$TRANSFORMER \
    generate.family=AcyP,HPr,HU \
    generate.guidance_scale=0.0,0.1,0.5,1.0,2.0,5.0
