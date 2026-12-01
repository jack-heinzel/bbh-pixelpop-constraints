#!/bin/bash
# Rusty: the flagship runs on gwtc5_erase1225 (chi_p beyond chi_eff erased for every PE sample at 12 < m1 < 25 Msun,
# macros/erase_catalog.py; injections unchanged; user, 2026-12-01). Same settings as the flagship runs (event Neff
# floor 100, likelihood correction, 20000 samples, long chains from prior draws, the same chain indices):
#   task 0, 1: Flexible  ppc_gwtc5_erase1225_k10            chains 0, 1
#   task 2, 3: Gaussian  ppc_gwtc5_erase1225_k100_gauss     chains 1, 2
# Build the catalog first (one GPU, PREP=1), then the chains after it. Submit from the repository:
#     jid=$(sbatch --parsable --array=0 --time=3:00:00 --export=ALL,PREP=1 submit_erase1225.sbatch)
#     sbatch --dependency=afterok:${jid} submit_erase1225.sbatch
# Slurm copies this script at submission, so editing it does not affect queued or running jobs.
#SBATCH --job-name=ppc-erase
#SBATCH --partition=gpu
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --constraint=a100-80gb|h100|h200
#SBATCH --exclude=workergpu168
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/slurm-%A_%a.out

cd "$SLURM_SUBMIT_DIR"
module purge                      # no cuda/cudnn modules: jax brings its own CUDA libraries
unset JAX_PLATFORMS
PY=~/venvs/gwjax313/bin/python
L=results/logs; LOG=$L/launch.log
mkdir -p $L
J="job $SLURM_ARRAY_JOB_ID.$SLURM_ARRAY_TASK_ID"
if [ -n "$PREP" ]; then
    echo "$(date '+%F %H:%M') $J on $(hostname): erase_catalog" >> $LOG
    export XLA_PYTHON_CLIENT_MEM_FRACTION=.9 OMP_NUM_THREADS=1
    JAX_PLATFORMS=cuda $PY macros/erase_catalog.py > $L/erase_catalog.log 2>&1
    rc=$?; echo "$(date '+%F %H:%M') $J: end erase_catalog (exit $rc)" >> $LOG
    exit $rc
fi
M=(field field gauss gauss); K=(10 10 100 100); C=(0 1 1 2)
model=${M[$SLURM_ARRAY_TASK_ID]}; k=${K[$SLURM_ARRAY_TASK_ID]}; c=${C[$SLURM_ARRAY_TASK_ID]}
cat=gwtc5_erase1225
# the GPU is ours alone (Slurm shows it as device 0), so XLA may take most of its memory
A="$cat --spin-mass-modes $k --spin-model $model --chain $c --device 0 --mem-fraction .9 --cpus $SLURM_CPUS_PER_TASK $*"
echo "$(date '+%F %H:%M') $J on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader)): $cat $model k=$k chain $c $*" >> $LOG
$PY run.py $A --check-only || exit 1
echo "$(date '+%F %H:%M') $J: start long $cat $model k=$k chain $c" >> $LOG
$PY run.py $A > $L/ppc_${cat}_k${k}_${model}_long_chain${c}.log 2>&1
rc=$?; echo "$(date '+%F %H:%M') $J: end long $cat $model k=$k chain $c (exit $rc)" >> $LOG
exit $rc
