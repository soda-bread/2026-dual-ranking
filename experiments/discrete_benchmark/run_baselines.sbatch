#!/usr/bin/env bash
#SBATCH --job-name=discrete-baselines
#SBATCH --array=1-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --output=slurm-discrete-%A_%a.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
node=${SLURM_ARRAY_TASK_ID:-}

case "$node" in
    1) methods='Prob-MOEA/D' ;;
    2) methods='ParetoFlow' ;;
    3) methods='Prob-RVEA' ;;
    4) methods='MultipleModels-COM,TGPR-MO,DDMOEA-GAN' ;;
    5) methods='End2End-Vallina,MultipleModels-Vallina,MOBO-Vallina,PCD' ;;
    *) printf 'Run from the project root with sbatch or set SLURM_ARRAY_TASK_ID to 1 through 5.\n' >&2; exit 2 ;;
esac

if [[ ! -x .venv/bin/python ]]; then
    printf 'Expected a Python 3.11 environment at %s/.venv.\n' "$PWD" >&2
    exit 2
fi

# DDMOEA-GAN also detects CUDA internally. Run all five jobs on CPU.
export CUDA_VISIBLE_DEVICES=""

exec .venv/bin/python -u experiments/run_baselines.py \
    --discrete --methods "$methods" --device cpu --resume \
    --max-workers "${SLURM_CPUS_PER_TASK:-72}" \
    --output-dir "output/discrete_benchmark/baselines/node-$node" \
    "$@"
