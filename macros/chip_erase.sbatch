#!/bin/bash
# Rusty, one GPU: chi_p erase / shift importance weights for the low-chi_p 21 Msun events (macros/chip_erase.py
# compute): the model ln L at every posterior draw, on the original catalog and on six modified ones, for the two
# baseline runs. ~20-30 min per run. Submit from the repository:  sbatch macros/chip_erase.sbatch [<run> ...]
# Then, on the login node: python macros/chip_erase.py report
#SBATCH --job-name=ppc-chip-erase
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100-80gb|h100|h200
#SBATCH --exclude=workergpu168
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --output=results/logs/slurm-chip-erase-%j.out

cd "$SLURM_SUBMIT_DIR"
module purge                      # no cuda/cudnn modules: jax brings its own CUDA libraries
unset JAX_PLATFORMS
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9 OMP_NUM_THREADS=1
RUNS=${*:-ppc_gwtc5_k10 ppc_gwtc5_k100_gauss}
echo "$(date '+%F %H:%M') on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)): $RUNS"
JAX_PLATFORMS=cuda ~/venvs/gwjax313/bin/python macros/chip_erase.py prep || exit 1
JAX_PLATFORMS=cuda ~/venvs/gwjax313/bin/python macros/chip_erase.py compute $RUNS || exit 1
echo "$(date '+%F %H:%M') done"
