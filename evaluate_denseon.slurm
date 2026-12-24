#!/usr/bin/env bash
# From the repository root: sbatch evaluate_denseon.slurm
#SBATCH --job-name=denseon-compile
#SBATCH --partition=hlt_phd
#SBATCH --nodelist=g08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=denseon-compile-%j.log

exec bash "$SLURM_SUBMIT_DIR/evaluation/g08.sh" prepare DenseOn "$@"
