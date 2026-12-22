#!/bin/bash
# Step 3: CrAM's head selection for one cell: the authors' procedure rerun for this model in this prompt layout (find_heads.py), in
# fp32, on questions 900-939 of each benchmark. About 25 min on one GPU. Output: cram/data/heads/heads_scores_mean_<nq|trivia>_<RUN_NAME>.json.
# The paper's cell (llama3-inline) ships the authors' released lists under that name (a copy of heads_scores_mean_<ds>_llama3.json),
# so the step is a no-op there; delete the files to reselect.
set -e; source "$(dirname "$0")/../../env.sh"; export SLOT_FMT=$([ $CRAM_LAYOUT = inline ] || echo $CRAM_LAYOUT)   # empty for inline: CrAM's inline prompt (a nonempty SLOT_FMT selects on the slot layout)
for ds in nq trivia; do
  [ -f $CRAM_DIR/data/heads/heads_scores_mean_${ds}_${RUN_NAME}.json ] || DATASET=$ds TAG=$RUN_NAME N=40 DTYPE=fp32 $PY -u $CRAM_DIR/scripts/find_heads.py > $LOGS/${RUN_NAME}_find_heads_$ds.log 2>&1
done
echo "HEADS_DONE $RUN_NAME"
