#!/bin/bash

#SBATCH --nodes=3
#SBATCH --time=120:00:00
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=12
#SBATCH --output=ga-portfolio-%J.out
#SBATCH --job-name=ga-portfolio
#SBATCH --error=error-%J.err
#SBATCH --mem=16G

date
echo "Slurm nodes: $SLURM_JOB_NODELIST"
echo

# The anaconda3 module provides Python 3.8.3
module load anaconda/anaconda3
module list

# Workaround to ensure conda initializes the shell
source /apps/anaconda/anaconda3/etc/profile.d/conda.sh

# Job
source ~/CAP5512/bin/activate
srun python ga.py
deactivate
