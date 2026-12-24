#!/usr/bin/env bash
# Submitted by evaluate.slurm. Resubmit directly when the lookup is cached.
#SBATCH --job-name=portable-eval
#SBATCH --partition=hlt_phd
#SBATCH --nodelist=g08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=160G
#SBATCH --time=14-00:00:00
#SBATCH --output=portable-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate myenv
set -u

export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "Evaluating Portable-Nemotron on $(hostname) with $SLURM_CPUS_PER_TASK cores"
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$PWD/.venv-g08/bin/python" -u evaluate.py "$@"
