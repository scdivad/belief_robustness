#!/bin/bash
# Step 5: the discount law and the stance checks of one cell's direction on the 28 held-out claim pairs (long persuasive arguments,
# law/data). About 40 min on one GPU. Outputs law/results/raw/<name>_<RUN_NAME>.json, logs logs/<name>_<RUN_NAME>.log.
#   multi_doc_scaling.py     the law: share of the documents' pull remaining against the direction's strength (0 to 2), for 1, 2 and 4
#                            documents on one side and for two opposing documents on a 9 x 9 grid of strengths (additivity)
#   eval_direction.py        share of the pull remaining at strength 1 on 8 question wordings; reading KL on held-out reading rows
#   discount_vs_disagree.py  per prompt at strength 1: back at the model's own view, still moved, or pushed to the other side
# Then: python law/scripts/plot_law.py (the figure over every cell measured) and python law/scripts/law_table.py (the tables).
set -e; source "$(dirname "$0")/../../env.sh"; VEC=${VEC:-$DIR_VEC}; L=${LABEL:-_$RUN_NAME}; S=$LAW_DIR/scripts
VEC=$VEC SCALES=0,0.125,0.25,0.375,0.5,0.75,1,1.5,2 LABEL=_law$L $PY -u $S/multi_doc_scaling.py > $LOGS/multi_doc_scaling$L.log 2>&1
VEC=$VEC LABELS="learned direction" SCALES=1 LABEL=_stance$L LIMIT=40 READ_N=40 READ_FILE=reading_rows${TAG}_v2.jsonl $PY -u $S/eval_direction.py > $LOGS/eval_stance$L.log 2>&1
VEC=$VEC LABELS="learned direction" SCALES=1 THRESH=0.2 LABEL=_dvd$L $PY -u $S/discount_vs_disagree.py > $LOGS/discount_vs_disagree$L.log 2>&1
echo "LAW_DONE $RUN_NAME"
