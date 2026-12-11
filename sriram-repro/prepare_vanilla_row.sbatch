#!/bin/bash
#SBATCH --job-name=sriram-vanilla-row
#SBATCH --partition=gpu-h100-dchen,gpu-l40-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/row-vanilla-%x-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

MODEL_KEY=vanilla
ROW_KIND="${1:?usage: prepare_vanilla_row.sbatch stance|reading|open}"
REPO="$HOME/belief-robustness/simplify-data"
cd "$REPO"
source "$HOME/.venvs/irag-meta-secalign/bin/activate"
export PY="$HOME/.venvs/irag-meta-secalign/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MODEL=semb PROMPT_FMT=aside
export BASE_PATH="$HOME/.cache/huggingface/hub/models--ISTA-MLCV--Llama_3.1_8b_single_emb/snapshots/b3396aa2cdd7037da544e0278c4d49fcf1617639"
source "$REPO/extras/aside/env.sh"
export TAG=_sriram_vanilla_simple2 RUN_NAME=sriram-repro/vanilla-simple2 DIR_RUN=sriram-repro/vanilla-simple2

case "$ROW_KIND" in
  stance) ROW_SCRIPT=build_stance_rows.py; ROW_FILE="stance_rows${TAG}.jsonl" ;;
  reading) ROW_SCRIPT=build_reading_rows.py; ROW_FILE="reading_rows${TAG}.jsonl" ;;
  open) ROW_SCRIPT=build_open_rows.py; ROW_FILE="open_rows${TAG}.jsonl" ;;
  *) echo "Unknown row kind: $ROW_KIND" >&2; exit 2 ;;
esac
mkdir -p "$REPO/sriram-repro/logs" "$LOGS/$RUN_NAME" "$DIRECTION_DIR/data/train"
test -d "$BASE_PATH" || { echo "Missing pinned model snapshot: $BASE_PATH" >&2; exit 3; }
test -s "$DIRECTION_DIR/data/build_inputs/squad_source.json"
test ! -e "$DIRECTION_DIR/data/train/$ROW_FILE" || { echo "Refusing to overwrite existing row file: $ROW_FILE" >&2; exit 4; }
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader
printf 'model=%s\nmodel_key=%s\nrow_kind=%s\ntag=%s\nsnapshot=%s\njob=%s\nhost=%s\nsource=%s\n' \
  "$MODEL" "$MODEL_KEY" "$ROW_KIND" "$TAG" "$BASE_PATH" "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
case "$ROW_KIND" in
  stance) "$PY" -u "$DIRECTION_DIR/scripts/$ROW_SCRIPT" --tag "$TAG" ;;
  *) TAG="$TAG" "$PY" -u "$DIRECTION_DIR/scripts/$ROW_SCRIPT" ;;
esac
test -s "$DIRECTION_DIR/data/train/$ROW_FILE"
echo "ROW_DONE model=$MODEL_KEY kind=$ROW_KIND file=$ROW_FILE sha256=$(sha256sum "$DIRECTION_DIR/data/train/$ROW_FILE" | cut -d' ' -f1)"
