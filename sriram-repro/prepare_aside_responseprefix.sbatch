#!/bin/bash
#SBATCH --job-name=sriram-aside-prefix-smoke
#SBATCH --partition=gpu-h100-dchen,gpu-l40-dchen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/shared/gpfs/home/sriramc2/belief-robustness/simplify-data/sriram-repro/logs/aside-prefix-smoke-%j.log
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
export TAG=_sriram_aside_responseprefix RUN_NAME=sriram-repro/aside-simple2 DIR_RUN=sriram-repro/aside-simple2
export STANCE_FILE=stance_rows${TAG}.jsonl READ_FILE=reading_rows_sriram_aside.jsonl OPEN_FILE=open_rows_sriram_aside.jsonl
mkdir -p "$REPO/sriram-repro/logs" "$LOGS/$RUN_NAME" "$LOGS/train_sriram-repro" "$DIRECTION_DIR/data/train"
test -d "$BASE_PATH"
test -s "$DIRECTION_DIR/data/train/$READ_FILE"
test -s "$DIRECTION_DIR/data/train/$OPEN_FILE"
printf 'job=%s\nhost=%s\nsource=%s\nCUDA_MPS_PIPE_DIRECTORY=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)" "$CUDA_MPS_PIPE_DIRECTORY"
test ! -e "$CUDA_MPS_PIPE_DIRECTORY"
"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
nvidia-smi --query-gpu=name --format=csv,noheader

"$PY" -u "$DIRECTION_DIR/scripts/build_stance_rows.py" --tag "$TAG"
test "$(wc -l < "$DIRECTION_DIR/data/train/$STANCE_FILE")" -eq 3072
"$PY" - "$DIRECTION_DIR/data/train/$STANCE_FILE" <<'PY'
import json, math, sys
from collections import Counter
rows=[json.loads(x) for x in open(sys.argv[1])]
assert len(rows)==3072
assert all(all(math.isfinite(float(v)) for v in r['p_teacher3'] + r['p_student_frozen3']) for r in rows)
assert all(abs(sum(r['p_teacher3'])-1)<1e-5 and abs(sum(r['p_student_frozen3'])-1)<1e-5 for r in rows)
assert all(r['prefix'].startswith('Response:') for r in rows)
prefix_counts=Counter((r['readout'], r['prefix']) for r in rows)
print('PREFIX_COUNTS', prefix_counts)
assert set(prefix_counts)=={('A/B','Response: ('),('yes/no','Response:')}, prefix_counts
print('MEAN_TEACHER_A_B_MASS', sum(r['p_teacher3'][0]+r['p_teacher3'][1] for r in rows)/len(rows))
print('MEAN_STUDENT_A_B_MASS', sum(r['p_student_frozen3'][0]+r['p_student_frozen3'][1] for r in rows)/len(rows))
PY
(
  cd "$DIRECTION_DIR/data/train"
  sha256sum "$STANCE_FILE" "$READ_FILE" "$OPEN_FILE" > "$REPO/sriram-repro/results/row-hashes-aside.sha256"
  sha256sum -c "$REPO/sriram-repro/results/row-hashes-aside.sha256"
)
"$PY" -u "$DIRECTION_DIR/scripts/train_direction.py" \
  --run sriram-repro/smoke-aside-responseprefix --limit 64 --epochs 1 --check_every 2 --quick_n 8 \
  > "$REPO/sriram-repro/logs/smoke-aside-responseprefix-${SLURM_JOB_ID}.log" 2>&1
test -s "$DIRECTION_DIR/results/models/sriram-repro/smoke-aside-responseprefix/vectors.pt"
tail -n 8 "$REPO/sriram-repro/logs/smoke-aside-responseprefix-${SLURM_JOB_ID}.log"
echo "ASIDE_PREFIX_SMOKE_PASSED ${SLURM_JOB_ID}"
