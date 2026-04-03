#!/bin/bash
#SBATCH --partition=ampere
#SBATCH --account=mli:cider-ml
#SBATCH --job-name=debug
#SBATCH --gpus 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=15:00:00
#SBATCH --output=debug%j.txt
#SBATCH --error=debug%j.txt

# Set container image path
export SINGULARITY_IMAGE_PATH=/sdf/group/neutrino/images/develop.sif

# Run your training script inside the container
# singularity exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
#     $SINGULARITY_IMAGE_PATH python pretraining/fully_ssl_run.py

# New setup to run inside conda env
singularity exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
    $SINGULARITY_IMAGE_PATH \
    /sdf/group/neutrino/carsmith/miniconda3/envs/flash_ssl/bin/python \
    pretraining/fully_ssl_run.py