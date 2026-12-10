#!/bin/bash
#SBATCH --job-name=sriram-s2-repro
#SBATCH --partition=gpu-h100-dchen,gpu-l40-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/train-instruct-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
REPO="$HOME/belief-robustness/simplify-data"
cd "$REPO"
source "$HOME/.venvs/irag-meta-secalign/bin/activate"
export PY="$HOME/.venvs/irag-meta-secalign/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MODEL=sriram_instruct PROMPT_FMT=inline
export BASE_PATH="$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
export BASE_KIND=vanilla_sft TAG=_sriram_instruct_inline
source "$REPO/env.sh"
export TAG=_sriram_instruct_inline RUN_NAME=sriram-repro/instruct-inline-simple2 DIR_RUN=sriram-repro/instruct-inline-simple2
(
  cd "$DIRECTION_DIR/data/train"
  sha256sum -c "$REPO/sriram-repro/results/row-hashes-instruct-inline.sha256"
)
OUT="$DIRECTION_DIR/results/models/$DIR_RUN"
test ! -e "$OUT"
mkdir -p "$LOGS/train_sriram-repro" "$REPO/sriram-repro/logs"
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader
RUN="$DIR_RUN" bash "$DIRECTION_DIR/scripts/02_train.sh"
test -s "$OUT/vectors.pt"
echo "TRAIN_DONE_INSTRUCT_INLINE $(sha256sum "$OUT/vectors.pt")"
