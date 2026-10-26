#!/bin/bash
# Step 2: train the learned direction for one cell (MODEL, PROMPT_FMT, RECIPE from scripts/env.sh): one vector per layer, added on the
# tokens of the marked text. Rows: 3,072 stance rows + the reading rows (weight 3) + the open-question rows (weight 3), lr 5e-4, 2 epochs.
# About 50 min on one 40 GB GPU. Output: results/models/<DIR_RUN>/vectors.pt, config.json, train_log.jsonl; log logs/train_<DIR_RUN>.log.
# STANCE_FILE / READ_FILE / WORLD_FILE (file names under data/train) and RUN may be set to train on other rows.
set -e; source "$(dirname "$0")/env.sh"; cd $ROOT; RUN=${RUN:-$DIR_RUN}
STANCE_FILE=${STANCE_FILE:-trustset_aside$TAG.jsonl} READ_FILE=${READ_FILE:-reading_rows${TAG}${SFX}_v2.jsonl} WORLD_FILE=${WORLD_FILE:-world_rows${TAG}${SFX}.jsonl} \
  $PY -u scripts/train_direction.py --run $RUN --w_read ${W_READ:-3} --w_world ${W_WORLD:-3} --lr 5e-4 --quick_n 40 > logs/train_$RUN.log 2>&1
echo "TRAIN_DONE $RUN"
