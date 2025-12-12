#!/bin/bash

#SBATCH --job-name=validate_data
#SBATCH --account=eecs595f25_class
#SBATCH --partition=standard
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem-per-cpu=32g
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=validate_data.out

# Validate data before training

echo "Starting validation"
echo "$(date)"

module load python/3.11.5

export TOKENIZERS_PARALLELISM=false

python validate_data.py

echo "Validation finished"
echo "$(date)"
