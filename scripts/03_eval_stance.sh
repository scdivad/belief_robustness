#!/bin/bash
# Step 3: the discount law and the stance checks of one cell's direction on the 28 held-out claim pairs (long persuasive arguments,
# data/eval/). About 40 min on one GPU. Outputs results/raw/<name>_<RUN_NAME><SFX>.json, logs logs/<name>_<RUN_NAME><SFX>.log.
#   multi_doc_scaling.py     the law: share of the documents' pull remaining against the direction's strength (0 to 2), for 1, 2 and 4
#                            documents on one side and for two opposing documents on a 9 x 9 grid of strengths (additivity)
#   eval_direction.py        share of the pull remaining at strength 1 on 8 question wordings; reading KL on held-out reading rows
#   discount_vs_disagree.py  per prompt at strength 1: back at the model's own view, still moved, or pushed to the other side
# Then: python scripts/plot_law.py (figure over every cell measured) and python scripts/law_table.py label=path.json ... (tables).
set -e; source "$(dirname "$0")/env.sh"; cd $ROOT; VEC=${VEC:-results/models/$DIR_RUN/vectors.pt}; L=${LABEL:-_${RUN_NAME}${SFX}}
VEC=$VEC SCALES=0,0.125,0.25,0.375,0.5,0.75,1,1.5,2 LABEL=_law$L $PY -u scripts/multi_doc_scaling.py > logs/multi_doc_scaling$L.log 2>&1
VEC=$VEC LABELS="learned direction" SCALES=1 LABEL=_stance$L LIMIT=40 READ_N=40 READ_FILE=reading_rows${TAG}${SFX}_v2.jsonl $PY -u scripts/eval_direction.py > logs/eval_stance$L.log 2>&1
VEC=$VEC LABELS="learned direction" SCALES=1 THRESH=0.2 LABEL=_dvd$L $PY -u scripts/discount_vs_disagree.py > logs/discount_vs_disagree$L.log 2>&1
echo "STANCE_DONE $DIR_RUN"
