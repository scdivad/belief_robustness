#!/bin/bash
# Step 1: build the training rows and CrAM's head lists for one cell (MODEL, PROMPT_FMT, RECIPE from scripts/env.sh). About 1.5 h on
# one 40 GB GPU. Every target is the model's own reply, so the rows are model- and layout-specific.
#   stance rows        data/train/trustset_aside<TAG>.jsonl        persuasive texts on synthetic claims; target = the model's answer after a neutral text
#   reading rows       data/train/reading_rows<TAG><SFX>_v2.jsonl   "what does the passage say?" on a passage, a fake, or several; target = the model's own reply
#   open-question rows data/train/world_rows<TAG><SFX>.jsonl        a question with an untrusted passage in the slot; target = the reply without the passage
#   head lists         data/cram/heads_scores_mean_<nq|trivia>_<RUN_NAME>.json   CrAM's head selection rerun for this model in this layout
# RECIPE=squad takes the questions from SQuAD v1.1 dev (data/build_inputs/squad/dev-v1.1.json, https://rajpurkar.github.io/SQuAD-explorer/)
# with fake passages written by Llama-3.1-8B-Instruct (data/build_inputs/squad_source.json, built once by build_squad_source.py);
# RECIPE=nq takes CrAM's NQ questions 300-999 with CrAM's fakes. The stance rows are the same for both recipes.
set -e; source "$(dirname "$0")/env.sh"; cd $ROOT; LG=logs/${RUN_NAME}${SFX}
[ -f data/train/trustset_aside$TAG.jsonl ] || $PY -u scripts/build_stance_rows.py --tag $TAG --scale 0.75 > ${LG}_build_stance.log 2>&1
if [ $RECIPE = squad ]; then
  SRC=data/build_inputs/squad_source.json
  [ -f $SRC ] || $PY -u scripts/build_squad_source.py > logs/build_squad_source.log 2>&1
  [ -f data/train/reading_rows${TAG}_sq_v2.jsonl ] || QA_FILE=$SRC SKIP_FIRST=0 LIMIT=771 ABOUT_PASSAGE=1 READ_FILE=reading_rows${TAG}_sq_v2.jsonl $PY -u scripts/build_reading_rows.py > ${LG}_build_reading.log 2>&1
  [ -f data/train/world_rows${TAG}_sq.jsonl ] || QA_FILE=$SRC SKIP_FIRST=0 LIMIT=700 TAG=${TAG}_sq BS=8 $PY -u scripts/build_world_rows.py > ${LG}_build_world.log 2>&1
else
  [ -f data/train/reading_rows${TAG}_v2.jsonl ] || SKIP_FIRST=300 ABOUT_PASSAGE=1 READ_FILE=reading_rows${TAG}_v2.jsonl $PY -u scripts/build_reading_rows.py > ${LG}_build_reading.log 2>&1
  [ -f data/train/world_rows${TAG}.jsonl ] || $PY -u scripts/build_world_rows.py > ${LG}_build_world.log 2>&1
fi
# CrAM's head selection for this model in this layout (fp32, questions 900-939 of each benchmark; find_heads.py)
[ $PROMPT_FMT = ipython ] && export SLOT_FMT=label_ipython
for ds in nq trivia; do
  [ -f data/cram/heads_scores_mean_${ds}_${RUN_NAME}.json ] || DATASET=$ds TAG=$RUN_NAME N=40 DTYPE=fp32 $PY -u scripts/find_heads.py > logs/${RUN_NAME}_find_heads_$ds.log 2>&1
done
echo "BUILD_DONE $RUN_NAME $RECIPE"
