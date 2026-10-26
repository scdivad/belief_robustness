#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --mem=60G
#SBATCH --job-name=direction_cell
#SBATCH --array=0-3
#SBATCH --output=logs/cell_%A_%a.out
# One cell per array task on a Slurm cluster: 0 Llama-3.1 inline, 1 Llama-3.1 tool results, 2 Llama-3 inline, 3 Llama-3 tool results.
# RECIPE (squad, the default, or nq) is taken from the environment: sbatch --export=ALL,RECIPE=squad cluster/run_cell.sbatch.
# Add the cluster's partition, account, module loads and conda activation below (the reported runs used Expanse H100s with
# HF_HOME pointing at an offline Hugging Face cache; a cell takes about 2.5 h there: rows 20 min, heads 10 min, training 25 min,
# the law 25 min, the benchmarks 60 min). Each step skips what already exists, so a cell can be resubmitted after a time-out.
set -eo pipefail
# module load ...; conda activate ...; export HF_HOME=...; export HF_HUB_OFFLINE=1
cd "$(dirname "$0")/.."
CELLS=("llama31 inline" "llama31 ipython" "llama3 inline" "llama3 ipython"); read MODEL PROMPT_FMT <<< "${CELLS[${SLURM_ARRAY_TASK_ID:-0}]}"
export MODEL PROMPT_FMT RECIPE=${RECIPE:-squad}
nvidia-smi --query-gpu=name --format=csv,noheader
bash scripts/run_cell.sh
