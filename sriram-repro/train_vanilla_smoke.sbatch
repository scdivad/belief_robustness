#!/bin/bash
#SBATCH --job-name=sriram-vanilla-smoke
#SBATCH --partition=gpu-h100-dchen,gpu-l40-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/smoke-vanilla-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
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
export STANCE_FILE=stance_rows${TAG}.jsonl READ_FILE=reading_rows${TAG}.jsonl OPEN_FILE=open_rows${TAG}.jsonl
ROWS="$DIRECTION_DIR/data/train"
OUT="$DIRECTION_DIR/results/models/sriram-repro/smoke-vanilla-simple2"
test -d "$BASE_PATH"
test -s "$DIRECTION_DIR/data/build_inputs/squad_source.json"
test ! -e "$OUT"
mkdir -p "$REPO/sriram-repro/logs" "$LOGS/$RUN_NAME" "$LOGS/train_sriram-repro"
(cd "$ROWS" && sha256sum -c "$REPO/sriram-repro/results/row-hashes-vanilla-simple2.sha256")
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader
printf 'model=%s\nsnapshot=%s\nrows=%s\njob=%s\nhost=%s\nsource=%s\n' "$MODEL" "$BASE_PATH" "$TAG" "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
"$PY" -u "$DIRECTION_DIR/scripts/train_direction.py" --run sriram-repro/smoke-vanilla-simple2 --limit 64 --epochs 1 --check_every 2 --quick_n 8 > "$REPO/sriram-repro/logs/smoke-vanilla-simple2-${SLURM_JOB_ID}.log" 2>&1
test -s "$OUT/vectors.pt"
echo "VANILLA_SMOKE_DONE $(sha256sum "$OUT/vectors.pt")"
