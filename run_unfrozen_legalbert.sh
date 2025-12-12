#!/bin/bash

#SBATCH --job-name=unfrozen_legalbert
#SBATCH --account=eecs595f25_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=64g
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=unfrozen_legalbert.out

# Run unfrozen BERT fine-tuning

echo "Starting unfrozen fine-tuning"

module load python/3.11.5

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT="legal-bert-training"
export TOKENIZERS_PARALLELISM=false

python unfrozen_legalbert.py

echo "Fine-tuning finished"
