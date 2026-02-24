#!/bin/bash
#SBATCH -A uqgroup
#SBATCH --job-name=temoa_t1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=340G
#SBATCH --time=36:00:00
#SBATCH -o slurm_%x_%j.out
#SBATCH -e slurm_%x_%j.err

set -euo pipefail
module purge
module load miniforge
conda activate temoa-py3.11
export GRB_LICENSE_FILE="$HOME/gurobi.lic"
export PYTHONUNBUFFERED=1

cd "$HOME/temoa/temoa"

# Stronger stdin feed for that prompt: bash here-string sends a newline
python -u temoa_model/temoa_model.py --config temoa_model/config_sample <<< $'\n'