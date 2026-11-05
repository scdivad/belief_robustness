#!/bin/bash
# First run of the simplified recipe (2026-11-05), Llama-3.1 inline on one GPU: rows, a training smoke, training, CrAM's benchmarks
# (no defence, CrAM with the existing llama31-inline head lists, the new direction). New names throughout, so the released direction
# and benchmark outputs are untouched: direction_llama31-inline-simple, cram/results/raw_simplify.
# Usage: CUDA_VISIBLE_DEVICES=1 bash direction/scripts/run_simplify_l31i.sh
set -e; export MODEL=llama31 PROMPT_FMT=inline RUN_NAME=llama31-inline-simple
source "$(dirname "$0")/../../env.sh"
bash $DIRECTION_DIR/scripts/01_build_rows.sh
echo "ROWS_OK $(date -u +%H:%M)"
$PY -u $DIRECTION_DIR/scripts/train_direction.py --run smoke_simple --limit 64 --epochs 1 --check_every 2 --quick_n 8 \
  > $LOGS/train_smoke_simple.log 2>&1
grep -q TRAIN_DONE $LOGS/train_smoke_simple.log; echo "SMOKE_OK $(date -u +%H:%M)"
bash $DIRECTION_DIR/scripts/02_train.sh
echo "TRAINED $(date -u +%H:%M)"
RAW_DIR=$CRAM_DIR/results/raw_simplify HEADS_TAG=llama31-inline bash $CRAM_DIR/scripts/04_eval_cram.sh
echo "SIMPLIFY_RUN_DONE $(date -u +%H:%M)"
