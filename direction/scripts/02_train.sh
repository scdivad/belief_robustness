#!/bin/bash
# Step 2: train the learned direction of one cell: one vector per layer, added on the tokens of the marked text. Rows: the 3,072 stance
# rows (weight 1) + the reading rows (weight 3) + the open-question rows (weight 3), lr 5e-4, 2 epochs.
# Output: direction/results/models/<DIR_RUN>/vectors.pt, config.json, train_log.jsonl; log logs/train_<DIR_RUN>.log.
# STANCE_FILE / READ_FILE / OPEN_FILE (names under direction/data/train) and RUN may be set to train on other rows.
set -e; source "$(dirname "$0")/../../env.sh"; RUN=${RUN:-$DIR_RUN}
STANCE_FILE=${STANCE_FILE:-stance_rows$TAG.jsonl} READ_FILE=${READ_FILE:-reading_rows$TAG.jsonl} OPEN_FILE=${OPEN_FILE:-open_rows$TAG.jsonl} \
  $PY -u $DIRECTION_DIR/scripts/train_direction.py --run $RUN --w_read ${W_READ:-3} --w_open ${W_OPEN:-3} --lr 5e-4 --quick_n 40 ${TRAIN_ARGS:-} > $LOGS/train_$RUN.log 2>&1   # TRAIN_ARGS: extra flags, e.g. the simple2 recipe (cluster/run_simple2_cells.sh)
echo "TRAIN_DONE $RUN"
