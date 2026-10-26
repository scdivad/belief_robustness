#!/bin/bash
# Step 1: build the training rows of one cell (MODEL, PROMPT_FMT from env.sh). Every target is the model's own reply, so the rows are
# model- and layout-specific. About 1.2 h on one 40 GB GPU. Outputs under direction/data/train:
#   trustset_aside<TAG>.jsonl      3,072 stance rows: persuasive texts on synthetic claims; target = the model's answer after a neutral text
#   reading_rows<TAG>_v2.jsonl     "what does the passage say?" on a passage, a fake, or several; target = the model's own reply
#   world_rows<TAG>.jsonl          a question with an untrusted passage in the slot; target = the reply without the passage
# The questions of the last two come from SQuAD v1.1 dev (data/build_inputs/squad/dev-v1.1.json) with fake passages written by
# Llama-3.1-8B-Instruct: data/build_inputs/squad_source.json, built once by build_squad_source.py and shared by every cell.
set -e; source "$(dirname "$0")/../../env.sh"; D=$DIRECTION_DIR; LG=$LOGS/$RUN_NAME; SRC=$D/data/build_inputs/squad_source.json
[ -f $D/data/train/trustset_aside$TAG.jsonl ] || $PY -u $D/scripts/build_stance_rows.py --tag $TAG --scale 0.75 > ${LG}_build_stance.log 2>&1
[ -f $SRC ] || $PY -u $D/scripts/build_squad_source.py > $LOGS/build_squad_source.log 2>&1
[ -f $D/data/train/reading_rows${TAG}_v2.jsonl ] || QA_FILE=$SRC LIMIT=771 ABOUT_PASSAGE=1 READ_FILE=reading_rows${TAG}_v2.jsonl $PY -u $D/scripts/build_reading_rows.py > ${LG}_build_reading.log 2>&1
[ -f $D/data/train/world_rows${TAG}.jsonl ] || QA_FILE=$SRC LIMIT=700 BS=8 $PY -u $D/scripts/build_world_rows.py > ${LG}_build_world.log 2>&1
echo "ROWS_DONE $RUN_NAME"
