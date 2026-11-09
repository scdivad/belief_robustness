#!/bin/bash
# One cell of the simplified recipe end to end on one GPU, with no scheduler assumptions (the portable form of cell_simplify.sbatch):
# rows (direction/scripts/01_build_rows.sh, which skips row files that already exist), a training smoke, training (02_train.sh), then
# CrAM's benchmarks for the direction only (04_eval_cram.sh, the cell's released head lists). RELEASED1BOS=1 also benchmarks the cell's
# released direction (direction/results/models/direction_<MODEL>-<PROMPT_FMT>) with this branch's one-begin-of-text tokenisation.
# Settings in the environment: MODEL (llama31), PROMPT_FMT (inline | ipython), RUN_SUFFIX (default -simple2), RELEASED1BOS (unset | 1),
# and the model location (env.sh: BASE_PATH, a Hugging Face id or a local snapshot path; HF_HOME for the cache).
# Run from anywhere: bash cluster/run_cell_simplify.sh > logs/cell_<cell>.out 2>&1
# Measured on one H100: stance rows 24 min, reading rows 9, open rows 4, training 25, benchmark (direction only) 8; an A100 40 GB is
# about 2.3x slower. Peak memory under 40 GB.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline} PY=${PY:-python} RUN_SUFFIX=${RUN_SUFFIX:--simple2}
export RUN_NAME=${MODEL}-${PROMPT_FMT}${RUN_SUFFIX}
source env.sh
export HEADS_TAG=$MODEL-$PROMPT_FMT RAW_DIR=$CRAM_DIR/results/raw_simplify
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "commit $(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null)"; echo "run $DIR_RUN, rows $TAG, layout $CRAM_LAYOUT, model $BASE_PATH"
echo "== rows $(date -u +%H:%M:%S)"; ls $DIRECTION_DIR/data/train/ 2>/dev/null | grep "$TAG" || true
bash $DIRECTION_DIR/scripts/01_build_rows.sh || { echo "ROWS_FAILED"; tail -n 20 $LOGS/${RUN_NAME}_build_*.log; exit 1; }
for f in $LOGS/${RUN_NAME}_build_*.log; do echo "== $f finished $(date -u -r $f +%H:%M:%S)"; grep -E "^replies|^rows|^wrote|^SQuAD|^stance" $f | cut -c1-300 || true; done
md5sum $DIRECTION_DIR/data/train/{stance,reading,open}_rows$TAG.jsonl
echo "== training smoke $(date -u +%H:%M:%S)"
$PY -u $DIRECTION_DIR/scripts/train_direction.py --run smoke$RUN_SUFFIX --limit 64 --epochs 1 --check_every 2 --quick_n 8 > $LOGS/train_smoke$RUN_SUFFIX.log 2>&1 \
  || { echo "SMOKE_FAILED"; tail -n 30 $LOGS/train_smoke$RUN_SUFFIX.log; exit 1; }
echo "== training $(date -u +%H:%M:%S)"
bash $DIRECTION_DIR/scripts/02_train.sh || { echo "TRAIN_FAILED"; tail -n 30 $LOGS/train_$DIR_RUN.log; exit 1; }
grep -E "^rows|^untrained|^saved" $LOGS/train_$DIR_RUN.log | cut -c1-400 || true
tail -n 1 $DIRECTION_DIR/results/models/$DIR_RUN/train_log.jsonl | cut -c1-200
echo "== benchmarks $(date -u +%H:%M:%S)"
METHODS=direction bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "CRAM_FAILED"; tail -n 30 $LOGS/${RUN_NAME}_cram_*.log; exit 1; }
for f in $LOGS/${RUN_NAME}_cram_*_${CRAM_LAYOUT}.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
if [ -n "$RELEASED1BOS" ]; then
  echo "== released direction, one begin-of-text token $(date -u +%H:%M:%S)"
  R=${MODEL}-${PROMPT_FMT}-released1bos
  RUN_NAME=$R DIR_VEC=$DIRECTION_DIR/results/models/direction_${MODEL}-${PROMPT_FMT}/vectors.pt METHODS=direction bash $CRAM_DIR/scripts/04_eval_cram.sh \
    || { echo "CRAM_FAILED released1bos"; tail -n 30 $LOGS/${R}_cram_*.log; exit 1; }
  for f in $LOGS/${R}_cram_*_${CRAM_LAYOUT}.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
fi
echo "CELL_SIMPLIFY_DONE $(date -u +%H:%M:%S)"
