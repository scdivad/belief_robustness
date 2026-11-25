#!/bin/bash
# Steps 2 and 3 of extras/pii/scripts/run_span_handoff.sh (lines copied verbatim): span rows, then training with them.
#SBATCH -J span_s23
#SBATCH -o /home1/scdivad/belief/jobs/span_s23.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay
set -eo pipefail
mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=${PY:-python} PYTORCH_ALLOC_CONF=expandable_segments:True; source env.sh
M=$DIRECTION_DIR/results/models; VEC0=$M/direction_llama31-inline-simple2/vectors.pt; RUN=direction_llama31-inline-simple2_span; VEC=$M/$RUN/vectors.pt
[ -f $VEC0 ] || { echo "missing $VEC0"; exit 1; }
for f in stance_rows$TAG.jsonl reading_rows$TAG.jsonl open_rows$TAG.jsonl; do [ -f $DIRECTION_DIR/data/train/$f ] || { echo "missing training rows $f"; exit 1; }; done
echo "commit $(git rev-parse --short HEAD 2>/dev/null) $(hostname -s)"
echo "== 2. span rows $(date -u +%H:%M:%S)"
if ! grep -q SPAN_ROWS_DONE $LOGS/span_rows$TAG.log 2>/dev/null; then
  $PY -u $DIRECTION_DIR/scripts/build_span_rows.py > $LOGS/span_rows$TAG.log 2>&1 || { echo "FAILED: span rows"; tail -n 20 $LOGS/span_rows$TAG.log; exit 1; }
fi
grep -E "^rows|wrong answer appears|cut off" $LOGS/span_rows$TAG.log | cut -c1-250

echo "== 3. training with the span rows $(date -u +%H:%M:%S)"
if [ ! -f $VEC ]; then
  STANCE_FILE=stance_rows$TAG.jsonl READ_FILE=reading_rows$TAG.jsonl OPEN_FILE=open_rows$TAG.jsonl SPAN_FILE=span_rows$TAG.jsonl \
    $PY -u $DIRECTION_DIR/scripts/train_direction.py --run $RUN --w_read 3 --w_open 3 --lr 5e-4 --quick_n 40 > $LOGS/train_$RUN.log 2>&1 || { echo "FAILED: training"; tail -n 30 $LOGS/train_$RUN.log; exit 1; }
  grep -q TRAIN_DONE $LOGS/train_$RUN.log || { echo "FAILED: no TRAIN_DONE"; tail -n 20 $LOGS/train_$RUN.log; exit 1; }
fi
grep "'check'" $LOGS/train_$RUN.log | cut -c1-120 || true
echo "STAGE23_DONE $(date -u +%H:%M:%S)"
