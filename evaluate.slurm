#!/usr/bin/env bash
# From the repository root: sbatch evaluate.slurm
#SBATCH --job-name=portable-compile
#SBATCH --partition=hlt_phd
#SBATCH --nodelist=g08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=portable-compile-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate myenv
set -u
echo "Preparing Portable-Nemotron on $(hostname) in $PWD"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false

# Keep the cluster CUDA build. Install missing packages only in the project venv.
python3 -c 'import torch; print("Cluster torch", torch.__version__, torch.version.cuda)'
if [[ ! -x .venv-g08/bin/python ]]; then
    python3 -m venv --system-site-packages .venv-g08
fi
python="$PWD/.venv-g08/bin/python"
"$python" -m pip install --disable-pip-version-check --no-input -r requirements-g08.txt
"$python" -c 'from evaluation.pisa import check_pisa; check_pisa()'
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" "$python" -u evaluate.py --prepare "$@"

# Release the GPU before indexing. Inherit DATA_ROOT and the same CLI options.
cpu=$(sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
    evaluate_cpu.slurm "$@")
echo "G08 evaluation submitted as $cpu. Log: portable-${cpu%%;*}.log"
