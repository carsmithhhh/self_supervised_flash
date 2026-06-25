#!/bin/bash
#SBATCH --partition=ampere
#SBATCH --account=neutrino:cider-nu
#SBATCH --job-name=depths11
#SBATCH --gpus 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=depths11%j.txt
#SBATCH --error=depths11%j.txt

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