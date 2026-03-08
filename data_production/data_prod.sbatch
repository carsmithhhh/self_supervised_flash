#!/bin/bash
#SBATCH --partition=ampere
#SBATCH --account=mli:cider-ml
#SBATCH --job-name=data_prod
#SBATCH --gpus 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=data_prod%j.txt
#SBATCH --error=data_prod%j.txt

# Set container image path
export SINGULARITY_IMAGE_PATH=/sdf/group/neutrino/images/develop.sif

# New setup to run inside conda env
singularity exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
    $SINGULARITY_IMAGE_PATH \
    /sdf/group/neutrino/carsmith/miniconda3/envs/flash_ssl/bin/python \
    data_production.py