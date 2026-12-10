#!/bin/bash
#SBATCH --job-name=sriram-prep-smoke
#SBATCH --partition=gpu-h100-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:30:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/prep-smoke-%j.log
set -euo pipefail
export CUDA_MPS_PIPE_DIRECTORY="/tmp/irag_disabled_mps_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"

REPO="$HOME/belief-robustness/simplify-data"
cd "$REPO"
source "$HOME/.venvs/irag-meta-secalign/bin/activate"
export PY="$HOME/.venvs/irag-meta-secalign/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$REPO/sriram-repro/logs" "$REPO/sriram-repro/results" "$REPO/direction/results/models/sriram-repro"
git rev-parse HEAD > "$REPO/sriram-repro/results/source-commit.txt"
printf '%s\n' "branch=$(git branch --show-current)" "job=${SLURM_JOB_ID:-local}" "host=$(hostname)" > "$REPO/sriram-repro/results/prep-metadata.txt"
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader

# Independent Instruct-inline row build and smoke; use David's trained recipe but a unique data/output namespace.
export MODEL=sriram_instruct PROMPT_FMT=inline
export BASE_PATH="$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
export BASE_KIND=vanilla_sft TAG=_sriram_instruct_inline
source "$REPO/env.sh"
export TAG=_sriram_instruct_inline RUN_NAME=sriram-repro/instruct-inline-simple2 DIR_RUN=sriram-repro/instruct-inline-simple2
mkdir -p "$LOGS/$RUN_NAME" "$LOGS/train_sriram-repro" "$REPO/sriram-repro/logs"
bash "$DIRECTION_DIR/scripts/01_build_rows.sh"
(
  cd "$DIRECTION_DIR/data/train"
  sha256sum stance_rows${TAG}.jsonl reading_rows${TAG}.jsonl open_rows${TAG}.jsonl \
    > "$REPO/sriram-repro/results/row-hashes-instruct-inline.sha256"
)
"$PY" -u "$DIRECTION_DIR/scripts/train_direction.py" \
  --run sriram-repro/smoke-instruct-inline --limit 64 --epochs 1 --check_every 2 --quick_n 8 \
  > "$REPO/sriram-repro/logs/smoke-instruct-inline-${SLURM_JOB_ID}.log" 2>&1
test -s "$DIRECTION_DIR/results/models/sriram-repro/smoke-instruct-inline/vectors.pt"
tail -n 3 "$REPO/sriram-repro/logs/smoke-instruct-inline-${SLURM_JOB_ID}.log"

# ASIDE uses the released checkpoint's native format (PROMPT_FMT=aside); build its own model-specific rows.
unset BASE_PATH BASE_KIND TAG MODEL_KIND
export MODEL=aside PROMPT_FMT=aside
export BASE_PATH="$HOME/.cache/huggingface/hub/models--ISTA-MLCV--Llama_3.1_8b_aside/snapshots/324a3b5e009cd00a2e8b533fd8562ee12f72bf94"
source "$REPO/extras/aside/env.sh"
export TAG=_sriram_aside RUN_NAME=sriram-repro/aside-simple2 DIR_RUN=sriram-repro/aside-simple2
mkdir -p "$LOGS/$RUN_NAME" "$LOGS/train_sriram-repro" "$REPO/sriram-repro/logs"
bash "$DIRECTION_DIR/scripts/01_build_rows.sh"
(
  cd "$DIRECTION_DIR/data/train"
  sha256sum stance_rows${TAG}.jsonl reading_rows${TAG}.jsonl open_rows${TAG}.jsonl \
    > "$REPO/sriram-repro/results/row-hashes-aside.sha256"
)
"$PY" -u "$DIRECTION_DIR/scripts/train_direction.py" \
  --run sriram-repro/smoke-aside --limit 64 --epochs 1 --check_every 2 --quick_n 8 \
  > "$REPO/sriram-repro/logs/smoke-aside-${SLURM_JOB_ID}.log" 2>&1
test -s "$DIRECTION_DIR/results/models/sriram-repro/smoke-aside/vectors.pt"
tail -n 3 "$REPO/sriram-repro/logs/smoke-aside-${SLURM_JOB_ID}.log"
echo "PREP_SMOKES_PASSED ${SLURM_JOB_ID}"
