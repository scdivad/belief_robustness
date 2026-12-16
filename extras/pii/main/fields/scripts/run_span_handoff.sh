#!/bin/bash
# The span experiments of 2026-11-23 on one GPU, no scheduler assumptions (RUN_SPAN_EXPERIMENTS.md at the repository root explains them).
# Steps, each skipped if its output already exists, so a run that died can be restarted with the same command:
#   1  span calibration, part 2: the benchmark's one-fake prompts with every answer-bearing sentence of the fake marked, and with every other
#      sentence marked, new inline direction, DIR_SCALE 1 and 0.5, NQ 300 and TriviaQA 1000 (about 15 min on an H100)
#   2  span rows: direction/scripts/build_span_rows.py (700 rows, teacher replies by the frozen model; about 6 min)
#   3  training: the recipe of record plus the span rows, 2 epochs -> direction/results/models/direction_llama31-inline-simple2_span (about 40 min on an H100, 75 on an A100)
#   4  on the span-trained direction: the PII usage experiment (extras/pii/main/fields/scripts/exp_pii_usage.py, about 10 min), the span calibration
#      conditions (one_fake, one_fake_span, one_fake_allspans, one_fake_ctrlspan at DIR_SCALE 1; about 10 min) and the direction benchmark (about 16 min)
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd); cd $ROOT; mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=${PY:-python} PYTORCH_ALLOC_CONF=expandable_segments:True; source env.sh
M=$DIRECTION_DIR/results/models; VEC0=$M/direction_llama31-inline-simple2/vectors.pt; RUN=direction_llama31-inline-simple2_span; VEC=$M/$RUN/vectors.pt
[ -f $VEC0 ] || { echo "missing $VEC0"; exit 1; }
for f in stance_rows$TAG.jsonl reading_rows$TAG.jsonl open_rows$TAG.jsonl; do [ -f $DIRECTION_DIR/data/train/$f ] || { echo "missing training rows $f: run direction/scripts/01_build_rows.sh first (about 40 min)"; exit 1; }; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true; echo "commit $(git rev-parse --short HEAD 2>/dev/null)"
RAW=$CRAM_DIR/results/raw_simplify
bench() {   # bench <RUN_NAME> <vectors> <DIR_SCALE> <conds> <log tag>: cram_eval.py through 04_eval_cram.sh, direction method only
  local rn=$1 vec=$2 sc=$3 conds=$4 tag=$5
  RUN_NAME=$rn DIR_VEC=$vec DIR_SCALE=$sc METHODS=direction CONDS="$conds" HEADS_TAG=llama31-inline RAW_DIR=$RAW EVAL_BS=${EVAL_BS:-8} LOG_TAG=$tag \
    bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "FAILED: benchmark $rn $tag"; tail -n 30 $LOGS/${rn}_cram_*$tag.log; exit 1; }
  for f in $LOGS/${rn}_cram_*_inline$tag.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
}
echo "== 1. span calibration, all answer sentences / all other sentences, new direction $(date -u +%H:%M:%S)"
bench llama31-inline-simple2 $VEC0 1 "one_fake_allspans one_fake_restspans" _span2
bench llama31-inline-simple2_s0.5 $VEC0 0.5 "one_fake_allspans one_fake_restspans" _span2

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

echo "== 4. the span-trained direction: PII usage, span calibration, benchmark $(date -u +%H:%M:%S)"
if ! grep -q PII_USAGE_DONE $LOGS/pii_usage_llama31-inline-span.log 2>/dev/null; then
  VEC=$VEC LABEL=_llama31-inline-span $PY -u extras/pii/main/fields/scripts/exp_pii_usage.py > $LOGS/pii_usage_llama31-inline-span.log 2>&1 || { echo "FAILED: PII"; tail -n 20 $LOGS/pii_usage_llama31-inline-span.log; exit 1; }
fi
sed -n '/^| prompt kind/,/^$/p' $LOGS/pii_usage_llama31-inline-span.log | cut -c1-200
bench llama31-inline-simple2_span $VEC 1 "one_fake one_fake_span one_fake_allspans one_fake_ctrlspan" _span
bench llama31-inline-simple2_span $VEC 1 "gpt1 gpt2 gpt3 one_fake g_lowonly" ""
echo "SPAN_HANDOFF_DONE $(date -u +%H:%M:%S)"
