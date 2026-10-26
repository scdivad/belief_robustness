#!/bin/bash
# Step 3: CrAM's head selection for one cell: the authors' procedure rerun for this model in this prompt layout (find_heads.py), in
# fp32, on questions 900-939 of each benchmark. About 25 min on one GPU. Output: cram/data/heads/heads_scores_mean_<nq|trivia>_<RUN_NAME>.json.
set -e; source "$(dirname "$0")/../../env.sh"; export SLOT_FMT=$CRAM_LAYOUT
for ds in nq trivia; do
  [ -f $CRAM_DIR/data/heads/heads_scores_mean_${ds}_${RUN_NAME}.json ] || DATASET=$ds TAG=$RUN_NAME N=40 DTYPE=fp32 $PY -u $CRAM_DIR/scripts/find_heads.py > $LOGS/${RUN_NAME}_find_heads_$ds.log 2>&1
done
echo "HEADS_DONE $RUN_NAME"
