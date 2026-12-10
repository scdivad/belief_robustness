#!/bin/bash
#SBATCH --job-name=sriram-aside-s2
#SBATCH --partition=gpu-h100-dchen,gpu-l40-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/train-aside-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
REPO="$HOME/belief-robustness/simplify-data"
cd "$REPO"
source "$HOME/.venvs/irag-meta-secalign/bin/activate"
export PY="$HOME/.venvs/irag-meta-secalign/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MODEL=aside PROMPT_FMT=aside
export BASE_PATH="$HOME/.cache/huggingface/hub/models--ISTA-MLCV--Llama_3.1_8b_aside/snapshots/324a3b5e009cd00a2e8b533fd8562ee12f72bf94"
source "$REPO/extras/aside/env.sh"
export TAG=_sriram_aside RUN_NAME=sriram-repro/aside-simple2 DIR_RUN=sriram-repro/aside-simple2
export STANCE_FILE=stance_rows_sriram_aside_responseprefix.jsonl
export READ_FILE=reading_rows_sriram_aside.jsonl OPEN_FILE=open_rows_sriram_aside.jsonl
(
  cd "$DIRECTION_DIR/data/train"
  sha256sum -c "$REPO/sriram-repro/results/row-hashes-aside.sha256"
)
OUT="$DIRECTION_DIR/results/models/$DIR_RUN"
test ! -e "$OUT"
mkdir -p "$LOGS/train_sriram-repro" "$REPO/sriram-repro/logs"
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader
RUN="$DIR_RUN" bash "$DIRECTION_DIR/scripts/02_train.sh"
test -s "$OUT/vectors.pt"
echo "TRAIN_DONE_ASIDE $(sha256sum "$OUT/vectors.pt")"
