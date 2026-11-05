#!/bin/bash
# A small sample of every row kind with the current builders (about 2% of the stance rows, a tenth of the SQuAD rows, 8 of each other
# source), written as *_smoke<TAG>.jsonl so the full files are not touched; then rendered by doc/dump_training_rows.py.
# Usage: CUDA_VISIBLE_DEVICES=0 bash direction/scripts/smoke_rows.sh
set -e; source "$(dirname "$0")/../../env.sh"; D=$DIRECTION_DIR/scripts; T=_smoke$TAG
$PY -u $D/build_stance_rows.py --tag $T --scale 0.02 > $LOGS/smoke_stance$TAG.log 2>&1
TAG=$T SCALE=0.1 $PY -u $D/build_reading_rows.py > $LOGS/smoke_reading$TAG.log 2>&1
TAG=$T SCALE=0.1 $PY -u $D/build_open_rows.py > $LOGS/smoke_open$TAG.log 2>&1
echo "SMOKE_ROWS_DONE $T"
