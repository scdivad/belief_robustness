#!/bin/bash
# CrAM against the simple3 direction on CrAM's benchmarks (NQ, TriviaQA), Qwen3-8B, inline layout (RUN_CRAM_QWEN.md). The Llama cell's recipe
# (cluster/cram_simplify.sbatch, cram/scripts/03_find_heads.sh and 04_eval_cram.sh) with Qwen3-8B, on two GPUs:
#   1. CrAM's head selection for Qwen3-8B (find_heads.py, fp32, NQ and TriviaQA questions 900-939; CHECK=1 compares the layer loop with full
#      forwards on the first question), NQ on GPU g0 and TriviaQA on GPU g1 in parallel;
#   2. a 16-question smoke of each method (NQ, one_fake); the run stops if it fails;
#   3. the benchmark: no defence, CrAM (the top 894 / 506 heads of step 1) and the direction; conditions gpt1 gpt2 gpt3 one_fake g_lowonly and
#      the scale rows; NQ 0-299 on g0, TriviaQA 0-999 on g1 in parallel. 64 new tokens, greedy, batch 8.
# BASE_PATH = Qwen/Qwen3-8B at revision b968826d9c46dd6066d109eabc6255188de91218 (snapshot directory); GPUS = two ids (default "0 1").
# Steps resume: head lists that exist are kept; benchmark files that exist are skipped. Ends with CRAM_QWEN_DONE in logs/cram_qwen.status.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs
: "${BASE_PATH:?set BASE_PATH to the model}"; read -r G0 G1 <<< "${GPUS:-0 1}"
M=${M:-qwen3_8b}   # qwen3_8b (RUN_CRAM_QWEN.md) | gemma3_4b (RUN_GEMMA3.md: CrAM's head counts as shares of the model's 272 heads, HEADS_FRAC=1)
case $M in
  qwen3_8b)  TG=_q3_8b_inline ;;
  gemma3_4b) TG=_g3_4b_inline; export HEADS_FRAC=1 ;;
  *) echo "unknown M=$M"; exit 1 ;;
esac
export MODEL=$M PROMPT_FMT=inline BASE_KIND=vanilla_sft TAG=$TG CHAT_THINK=0 RUN_NAME=$M-inline-simple3 MODEL_KIND=hf PY=${PY:-python}
export DIR_VEC=$ROOT/direction/results/models/direction_$M-inline-simple3/vectors.pt
source env.sh
export RAW_DIR=$CRAM_DIR/results/raw_simplify HEADS_TAG=$M-inline METHODS="no_defence cram direction"
S=$LOGS/cram_$M.status; [ $M = qwen3_8b ] && S=$LOGS/cram_qwen.status
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
on() { CUDA_VISIBLE_DEVICES=$1 HIP_VISIBLE_DEVICES=$1 "${@:2}"; }
[ -f $DIR_VEC ] || { say "FAILED: no direction at $DIR_VEC"; exit 1; }
say "start: $M on GPUs $G0 $G1, commit $(git rev-parse --short HEAD), model $BASE_PATH"
heads() {   # gpu dataset
  local F=$CRAM_DIR/data/heads/heads_scores_mean_$2_$HEADS_TAG.json; [ -f $F ] && return 0
  # SLOT_FMT empty for the inline layout: find_heads.py then uses CrAM's inline prompt (kind cram), the one CrAM is evaluated on; a nonempty
  # SLOT_FMT, "inline" included, would select on the slot layout (an Alpaca system message, each passage an Input: user turn)
  on $1 env SLOT_FMT=$([ $CRAM_LAYOUT = inline ] || echo $CRAM_LAYOUT) DATASET=$2 TAG=$HEADS_TAG N=40 DTYPE=fp32 CHECK=1 $PY -u $CRAM_DIR/scripts/find_heads.py > $LOGS/${RUN_NAME}_find_heads_$2.log 2>&1
  grep -q HEADS_DONE $LOGS/${RUN_NAME}_find_heads_$2.log && say "heads $2 done" || { say "FAILED: heads $2 (see $LOGS/${RUN_NAME}_find_heads_$2.log)"; return 1; }
}
( heads $G0 nq ) & a=$!; ( heads $G1 trivia ) & b=$!; wait $a || exit 1; wait $b || exit 1
c=""; for m in $METHODS; do c="${c:+$c,}${m}__one_fake"; done
on $G0 env HEADS_FILE=heads_scores_mean_nq_${HEADS_TAG}.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke \
  $PY -u $CRAM_DIR/scripts/cram_eval.py --dataset nq --conds $c --limit 16 --bs 8 --max_new 64 > $LOGS/${RUN_NAME}_smoke.log 2>&1 \
  || { say "FAILED: smoke (see $LOGS/${RUN_NAME}_smoke.log)"; tail -n 30 $LOGS/${RUN_NAME}_smoke.log; exit 1; }
grep -E "^nq " $LOGS/${RUN_NAME}_smoke.log | cut -c1-200 | tee -a $S; say "smoke done"
( on $G0 env DATASETS=nq bash $CRAM_DIR/scripts/04_eval_cram.sh ) & a=$!; ( on $G1 env DATASETS=trivia bash $CRAM_DIR/scripts/04_eval_cram.sh ) & b=$!
ok=1; wait $a || ok=0; wait $b || ok=0
for f in $LOGS/${RUN_NAME}_cram_*_${CRAM_LAYOUT}.log; do echo "== $f" >> $S; grep -E "^(nq|trivia) " $f | cut -c1-200 >> $S; done
[ $ok = 1 ] && say "$([ $M = qwen3_8b ] && echo CRAM_QWEN_DONE || echo CRAM_${M}_DONE)" || say "FAILED: benchmark (see $LOGS/${RUN_NAME}_cram_*.log)"
