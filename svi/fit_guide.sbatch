#!/bin/bash
# Rusty: fit the candidate SVI guides to the mass field's MCMC draws (svi/fit_guide_to_chains.py) on one GPU.
#     sbatch svi/fit_guide.sbatch          (from the repository)
#SBATCH --job-name=svi-guide
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100-80gb|h100|h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=results/logs/slurm-svi-guide-%j.out

cd "$SLURM_SUBMIT_DIR"
module purge
module load texlive/20240312      # plot_style uses usetex
unset JAX_PLATFORMS
echo "$(date '+%F %H:%M') on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader))"
~/venvs/gwjax313/bin/python -u svi/fit_guide_to_chains.py
