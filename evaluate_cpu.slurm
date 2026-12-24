#!/usr/bin/env bash
# Resume with sbatch evaluate_cpu.slurm or sbatch evaluate_cpu.slurm DenseOn.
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

exec bash "$SLURM_SUBMIT_DIR/evaluation/g08.sh" evaluate "$@"
