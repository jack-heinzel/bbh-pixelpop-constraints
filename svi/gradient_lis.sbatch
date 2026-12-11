#!/bin/bash
# Rusty: gradient-based likelihood-informed subspace of the mass field with the actual likelihood (svi/gradient_lis.py),
# at the ppc_gwtc5_k100_gauss posterior draws (2 x 1000) and at 500 prior draws, on one GPU.
#     sbatch svi/gradient_lis.sbatch       (from the repository)
#SBATCH --job-name=svi-gradlis
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100-80gb|h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=results/logs/slurm-svi-gradlis-%j.out

cd "$SLURM_SUBMIT_DIR"
module purge                      # no cuda/cudnn modules: jax brings its own CUDA libraries
module load texlive/20240312      # plot_style uses usetex
unset JAX_PLATFORMS
echo "$(date '+%F %H:%M') on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader))"
~/venvs/gwjax313/bin/python -u svi/gradient_lis.py --n-prior 500
