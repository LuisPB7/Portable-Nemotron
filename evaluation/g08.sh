#!/usr/bin/env bash
# Common job body for the two teacher launchers and their CPU follow-up.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate myenv
set -u

stage=$1
shift
# Keep existing CPU submissions (no positional teacher) on Nemotron.
teacher=Nemotron
if [[ ${1:-} == DenseOn || ${1:-} == Nemotron ]]; then
    teacher=$1
    shift
fi
venv=.venv-g08
prefix=portable
if [[ $teacher == DenseOn ]]; then
    venv=.venv-g08-denseon
    prefix=denseon
fi
python="$PWD/$venv/bin/python"
export TOKENIZERS_PARALLELISM=false

if [[ $stage == prepare ]]; then
    echo "Preparing $teacher on $(hostname) in $PWD"
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    # Separate environments allow both jobs to bootstrap concurrently.
    python3 -c 'import torch; print("Cluster torch", torch.__version__, torch.version.cuda)'
    if [[ ! -x $python ]]; then
        python3 -m venv --system-site-packages "$venv"
    fi
    "$python" -m pip install --disable-pip-version-check --no-input -r requirements-g08.txt
    "$python" -c 'from evaluation.pisa import check_pisa; check_pisa()'
    srun --cpus-per-task="$SLURM_CPUS_PER_TASK" "$python" -u evaluate.py --prepare "$@" --teacher "$teacher"

    # Pass the same teacher and options to the CPU job after releasing the GPU.
    cpu=$(sbatch --parsable --dependency="afterok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
        --job-name="$prefix-eval" --output="$prefix-%j.log" evaluate_cpu.slurm "$teacher" "$@")
    echo "G08 evaluation submitted as $cpu. Log: $prefix-${cpu%%;*}.log"
elif [[ $stage == evaluate ]]; then
    export CUDA_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    echo "Evaluating $teacher on $(hostname) with $SLURM_CPUS_PER_TASK cores"
    srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
        "$python" -u evaluate.py "$@" --teacher "$teacher"
else
    echo "Unknown job stage: $stage" >&2
    exit 2
fi
