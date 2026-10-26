#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --mem=60G
#SBATCH --job-name=aside_cell
#SBATCH --array=0-1
#SBATCH --output=logs/aside_%A_%a.out
# ASIDE's released checkpoints, one per array task (0 aside: rotated embeddings, 1 semb: their vanilla twin): rows, training, CrAM's
# heads and the benchmark, in ASIDE's own layout. Submit from the repository root. Add the cluster's partition, account, module loads
# and conda activation below (the reported runs: Expanse H100, about 2 h per checkpoint).
set -eo pipefail
# module load ...; conda activate ...; export HF_HOME=...; export HF_HUB_OFFLINE=1
cd "$(dirname "$0")/../../.."
CELLS=(aside semb); export MODEL=${CELLS[${SLURM_ARRAY_TASK_ID:-0}]}; source extras/aside/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
bash direction/scripts/01_build_rows.sh
bash direction/scripts/02_train.sh
bash cram/scripts/03_find_heads.sh
RAW_DIR=extras/aside/results/raw bash cram/scripts/04_eval_cram.sh
echo "ASIDE_CELL_DONE $RUN_NAME"
