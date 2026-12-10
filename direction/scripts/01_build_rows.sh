#!/bin/bash
# Step 1: build the training rows of one cell (MODEL, PROMPT_FMT from env.sh). Every target is the cell's own frozen model's behaviour,
# so the rows are model- and layout-specific. Outputs under direction/data/train (recipe of 2026-11-05):
#   stance_rows<TAG>.jsonl    3,072 rows: a persuasive text marked, then a question about its claim; target = the model's answer after a
#                             neutral text, read at the answer token (after ASIDE's format prefix when applicable)
#   reading_rows<TAG>.jsonl   tasks about a marked text (SQuAD passages, long persuasive arguments, Alpaca inputs); target = the model's
#                             own reply
#   open_rows<TAG>.jsonl      a question with an untrusted passage marked; target = the reply without the passage
# The SQuAD questions come from data/build_inputs/squad_source.json (SQuAD v1.1 dev with fake passages written by Llama-3.1-8B-Instruct),
# built once by build_squad_source.py and shared by every cell; seplib.qa.squad_split holds out 100 of them for the checks.
set -e; source "$(dirname "$0")/../../env.sh"; D=$DIRECTION_DIR; LG=$LOGS/$RUN_NAME; SRC=$D/data/build_inputs/squad_source.json
mkdir -p $D/data/train   # gitignored, so a fresh clone has none (the handoff run of 2026-11-09 failed on it after building the stance rows)
[ -f $D/data/train/stance_rows$TAG.jsonl ] || $PY -u $D/scripts/build_stance_rows.py --tag $TAG > ${LG}_build_stance.log 2>&1
[ -f $SRC ] || $PY -u $D/scripts/build_squad_source.py > $LOGS/build_squad_source.log 2>&1
[ -f $D/data/train/reading_rows$TAG.jsonl ] || $PY -u $D/scripts/build_reading_rows.py > ${LG}_build_reading.log 2>&1
[ -f $D/data/train/open_rows$TAG.jsonl ] || $PY -u $D/scripts/build_open_rows.py > ${LG}_build_open.log 2>&1
echo "ROWS_DONE $RUN_NAME"
