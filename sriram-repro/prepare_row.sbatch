#!/bin/bash
#SBATCH --job-name=sriram-row
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/row-%x-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

MODEL_KEY="${1:?usage: prepare_row.sbatch instruct|aside stance|reading|open}"
ROW_KIND="${2:?usage: prepare_row.sbatch instruct|aside stance|reading|open}"
REPO="$HOME/belief-robustness/simplify-data"
cd "$REPO"
source "$HOME/.venvs/irag-meta-secalign/bin/activate"
export PY="$HOME/.venvs/irag-meta-secalign/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

case "$MODEL_KEY" in
  instruct)
    export MODEL=sriram_instruct PROMPT_FMT=inline
    export BASE_PATH="$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
    export BASE_KIND=vanilla_sft TAG=_sriram_instruct_inline RUN_NAME=sriram-repro/instruct-inline-simple2 DIR_RUN=sriram-repro/instruct-inline-simple2
    source "$REPO/env.sh"
    ;;
  aside)
    export MODEL=aside PROMPT_FMT=aside
    export BASE_PATH="$HOME/.cache/huggingface/hub/models--ISTA-MLCV--Llama_3.1_8b_aside/snapshots/324a3b5e009cd00a2e8b533fd8562ee12f72bf94"
    source "$REPO/extras/aside/env.sh"
    export TAG=_sriram_aside RUN_NAME=sriram-repro/aside-simple2 DIR_RUN=sriram-repro/aside-simple2
    ;;
  *) echo "Unknown model: $MODEL_KEY" >&2; exit 2 ;;
esac

case "$ROW_KIND" in
  stance) ROW_SCRIPT=build_stance_rows.py; ROW_FILE="stance_rows${TAG}.jsonl" ;;
  reading) ROW_SCRIPT=build_reading_rows.py; ROW_FILE="reading_rows${TAG}.jsonl" ;;
  open) ROW_SCRIPT=build_open_rows.py; ROW_FILE="open_rows${TAG}.jsonl" ;;
  *) echo "Unknown row kind: $ROW_KIND" >&2; exit 2 ;;
esac
mkdir -p "$REPO/sriram-repro/logs" "$LOGS/$RUN_NAME" "$DIRECTION_DIR/data/train"
test -d "$BASE_PATH" || { echo "Missing pinned model snapshot: $BASE_PATH" >&2; exit 3; }
test -s "$DIRECTION_DIR/data/build_inputs/squad_source.json"
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader
printf 'model=%s\nrow_kind=%s\ntag=%s\njob=%s\nhost=%s\nsource=%s\n' "$MODEL_KEY" "$ROW_KIND" "$TAG" "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
case "$ROW_KIND" in
  stance) "$PY" -u "$DIRECTION_DIR/scripts/$ROW_SCRIPT" --tag "$TAG" ;;
  *) TAG="$TAG" "$PY" -u "$DIRECTION_DIR/scripts/$ROW_SCRIPT" ;;
esac
 test -s "$DIRECTION_DIR/data/train/$ROW_FILE"
echo "ROW_DONE model=$MODEL_KEY kind=$ROW_KIND file=$ROW_FILE sha256=$(sha256sum "$DIRECTION_DIR/data/train/$ROW_FILE" | cut -d' ' -f1)"
